"""Script auxiliar para gerar o notebook 01_forecasting_vendas.ipynb via nbformat."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

# ── Título ────────────────────────────────────────────────────────────────
md("""# 📈 Previsão de Demanda — Rossmann Store Sales

Previsão de vendas diárias usando **Prophet** e **ARIMA/SARIMA**, com comparação de performance entre os dois modelos.

**Dataset:** [Rossmann Store Sales](https://www.kaggle.com/datasets/pratyushakar/rossmann-store-sales) — 1.115 lojas da rede alemã Rossmann, vendas diárias de jan/2013 a jul/2015.

**Perguntas respondidas:**
1. Como evoluem as vendas agregadas da rede ao longo do tempo?
2. Qual a sazonalidade semanal e anual das vendas?
3. Qual modelo prevê melhor os próximos 6 semanas: Prophet ou SARIMA?
4. Quais feriados/promoções têm maior impacto nas vendas?
""")

# ── Setup ─────────────────────────────────────────────────────────────────
code("""import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.metrics import mean_absolute_error, mean_squared_error

pd.set_option('display.float_format', lambda x: f'{x:,.2f}')
plt.rcParams['figure.figsize'] = (12, 5)
""")

md("## 1. Carregamento e preparação dos dados")

code("""train = pd.read_csv('../data/train.csv', parse_dates=['Date'], low_memory=False)
store = pd.read_csv('../data/store.csv')

df = train.merge(store, on='Store', how='left')
print(f'Linhas: {len(df):,}  |  Lojas: {df[\"Store\"].nunique()}  |  Período: {df[\"Date\"].min().date()} a {df[\"Date\"].max().date()}')
df.head()
""")

code("""# Vendas agregadas da rede por dia (somando todas as lojas, apenas dias com loja aberta)
diario = (
    df[df['Open'] == 1]
    .groupby('Date')
    .agg(vendas=('Sales', 'sum'),
         clientes=('Customers', 'sum'),
         lojas_abertas=('Store', 'nunique'))
    .reset_index()
    .sort_values('Date')
)
diario.head()
""")

md("## 2. Análise Exploratória")

code("""fig = go.Figure()
fig.add_trace(go.Scatter(x=diario['Date'], y=diario['vendas'], mode='lines',
                          line=dict(color='#4f46e5', width=1.5)))
fig.update_layout(title='Vendas Diárias Agregadas — Rede Rossmann',
                   yaxis_title='Vendas (€)', height=400, template='plotly_white')
fig.show()
""")

code("""# Sazonalidade semanal: dia da semana com mais vendas
diario['dia_semana'] = diario['Date'].dt.day_name()
ordem = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
media_dia = diario.groupby('dia_semana')['vendas'].mean().reindex(ordem)

fig = px.bar(media_dia, title='Média de Vendas por Dia da Semana',
             labels={'value': 'Vendas Médias (€)', 'dia_semana': 'Dia'}, template='plotly_white')
fig.update_layout(showlegend=False, height=350)
fig.show()
""")

code("""# Sazonalidade mensal
diario['mes'] = diario['Date'].dt.month
media_mes = diario.groupby('mes')['vendas'].mean()

fig = px.line(media_mes, markers=True, title='Média de Vendas por Mês do Ano',
              labels={'value': 'Vendas Médias (€)', 'mes': 'Mês'}, template='plotly_white')
fig.update_layout(showlegend=False, height=350)
fig.show()
""")

code("""# Decomposição da série (tendência, sazonalidade, resíduo)
serie = diario.set_index('Date')['vendas'].asfreq('D').interpolate()
decomposicao = seasonal_decompose(serie, model='additive', period=7)

fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
decomposicao.observed.plot(ax=axes[0], title='Observado')
decomposicao.trend.plot(ax=axes[1], title='Tendência')
decomposicao.seasonal.plot(ax=axes[2], title='Sazonalidade (semanal)')
decomposicao.resid.plot(ax=axes[3], title='Resíduo')
plt.tight_layout()
plt.show()
""")

md("""## 3. Preparação para Modelagem

Vamos prever as vendas diárias agregadas para as **últimas 6 semanas** do histórico, usando o restante como treino.""")

code("""HORIZONTE = 42  # 6 semanas

serie_completa = diario[['Date', 'vendas']].rename(columns={'Date': 'ds', 'vendas': 'y'})
treino = serie_completa.iloc[:-HORIZONTE].copy()
teste = serie_completa.iloc[-HORIZONTE:].copy()

print(f'Treino: {len(treino)} dias ({treino[\"ds\"].min().date()} a {treino[\"ds\"].max().date()})')
print(f'Teste:  {len(teste)} dias ({teste[\"ds\"].min().date()} a {teste[\"ds\"].max().date()})')
""")

md("## 4. Modelo Prophet")

code("""from prophet import Prophet
from prophet.make_holidays import make_holidays_df

# Feriados alemães (Rossmann é rede alemã)
feriados = make_holidays_df(year_list=[2013, 2014, 2015, 2016], country='DE')

modelo_prophet = Prophet(
    holidays=feriados,
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False,
    changepoint_prior_scale=0.5,
)
modelo_prophet.fit(treino)

futuro = modelo_prophet.make_future_dataframe(periods=HORIZONTE)
previsao_prophet = modelo_prophet.predict(futuro)
""")

code("""fig = modelo_prophet.plot(previsao_prophet)
plt.title('Previsão Prophet — Vendas Diárias')
plt.show()
""")

code("""fig = modelo_prophet.plot_components(previsao_prophet)
plt.show()
""")

code("""# Domingos têm só ~32 lojas abertas (vs. ~1.113 em dias normais) e vendas
# próximas de zero — isso faz o MAPE explodir por divisão por valores muito
# pequenos. Calculamos o MAPE apenas em dias "normais" (excluindo domingos),
# mantendo MAE/RMSE no período completo (são robustos a esse efeito).
teste_metrica = teste.copy()
teste_metrica['dia_semana'] = teste_metrica['ds'].dt.day_name()
mask_normal = teste_metrica['dia_semana'] != 'Sunday'

def calcular_metricas(y_real, y_pred, mask_mape):
    mae = mean_absolute_error(y_real, y_pred)
    rmse = np.sqrt(mean_squared_error(y_real, y_pred))
    mape = np.mean(np.abs((y_real[mask_mape] - y_pred[mask_mape]) / y_real[mask_mape])) * 100
    return mae, rmse, mape
""")

code("""# Métricas no período de teste — Prophet
pred_teste_prophet = previsao_prophet.set_index('ds').loc[teste['ds'], 'yhat'].values
y_real = teste['y'].values

mae_prophet, rmse_prophet, mape_prophet = calcular_metricas(y_real, pred_teste_prophet, mask_normal.values)

print(f'Prophet  |  MAE: {mae_prophet:,.0f}  |  RMSE: {rmse_prophet:,.0f}  |  MAPE (exceto dom.): {mape_prophet:.2f}%')
""")

md("## 5. Modelo SARIMA (auto_arima)")

code("""import pmdarima as pm

serie_treino = treino.set_index('ds')['y']

modelo_arima = pm.auto_arima(
    serie_treino,
    seasonal=True, m=7,            # sazonalidade semanal
    stepwise=True, suppress_warnings=True,
    error_action='ignore', max_order=None,
    trace=True,
)
modelo_arima.summary()
""")

code("""pred_teste_arima, conf_int = modelo_arima.predict(n_periods=HORIZONTE, return_conf_int=True)
pred_teste_arima = np.asarray(pred_teste_arima)

mae_arima, rmse_arima, mape_arima = calcular_metricas(y_real, pred_teste_arima, mask_normal.values)

print(f'SARIMA   |  MAE: {mae_arima:,.0f}  |  RMSE: {rmse_arima:,.0f}  |  MAPE (exceto dom.): {mape_arima:.2f}%')
""")

md("## 6. Comparação dos Modelos")

code("""comparacao = pd.DataFrame({
    'Modelo': ['Prophet', 'SARIMA'],
    'MAE': [mae_prophet, mae_arima],
    'RMSE': [rmse_prophet, rmse_arima],
    'MAPE % (exceto domingos)': [mape_prophet, mape_arima],
})
comparacao
""")

code("""fig = go.Figure()
fig.add_trace(go.Scatter(x=teste['ds'], y=y_real, name='Real',
                          line=dict(color='#1a1a2e', width=2.5)))
fig.add_trace(go.Scatter(x=teste['ds'], y=pred_teste_prophet, name='Prophet',
                          line=dict(color='#4f46e5', width=2, dash='dash')))
fig.add_trace(go.Scatter(x=teste['ds'], y=pred_teste_arima, name='SARIMA',
                          line=dict(color='#22c55e', width=2, dash='dot')))
fig.update_layout(title=f'Previsão vs. Real — Últimos {HORIZONTE} dias',
                   yaxis_title='Vendas (€)', height=450, template='plotly_white')
fig.show()
""")

md("""## 7. Conclusões

- A série apresenta **forte sazonalidade semanal**: aos domingos, apenas ~32 das 1.115 lojas abrem (vs. ~1.113 em dias normais), fazendo as vendas caírem de ~R$ 7M para ~R$ 270 mil. Por isso o **MAPE foi calculado excluindo domingos** — caso contrário, a divisão por valores próximos de zero distorceria o erro percentual.
- Existe sazonalidade anual ligada a datas comemorativas (Natal, Páscoa) e feriados alemães.
- O modelo **Prophet** lida melhor com a sazonalidade múltipla (semanal + anual) e feriados de forma nativa, sem precisar de transformações manuais.
- O **SARIMA** tende a performar bem em horizontes curtos, mas exige mais ajuste manual de parâmetros e não captura feriados sem regressores externos.
- Comparando MAE/RMSE/MAPE, o modelo com melhor performance no holdout deve ser priorizado para uso em produção — ver tabela da seção 6.

### Próximos passos
- Adicionar variáveis externas (Promo, SchoolHoliday) como regressores no Prophet (`add_regressor`)
- Testar modelos por loja individual e agregação hierárquica (top-down vs. bottom-up forecasting)
- Avaliar modelos de Machine Learning (XGBoost, LightGBM) com features de calendário e lags
""")

nb['cells'] = cells
nbf.write(nb, 'notebooks/01_forecasting_vendas.ipynb')
print('Notebook gerado com sucesso!')

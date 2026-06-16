"""
Script para gerar imagens estáticas dos gráficos de forecasting para o README.
Uso: python generate_screenshots.py
"""

import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
OUT_DIR = os.path.join(os.path.dirname(__file__), 'images')
os.makedirs(OUT_DIR, exist_ok=True)

HORIZONTE = 42

LAYOUT = dict(plot_bgcolor='white', paper_bgcolor='white',
              font=dict(family='Arial', size=13),
              margin=dict(l=50, r=40, t=60, b=40))


def carregar_dados():
    train = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'), parse_dates=['Date'], low_memory=False)
    diario = (
        train[train['Open'] == 1]
        .groupby('Date')
        .agg(vendas=('Sales', 'sum'), lojas_abertas=('Store', 'nunique'))
        .reset_index()
        .sort_values('Date')
    )
    return diario


def gera_serie_completa(diario):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=diario['Date'], y=diario['vendas'], mode='lines',
        line=dict(color='#4f46e5', width=1.3),
        fill='tozeroy', fillcolor='rgba(79,70,229,0.06)',
    ))
    fig.update_layout(
        title='Vendas Diárias Agregadas — Rede Rossmann (2013–2015)',
        yaxis=dict(tickprefix='R$ '),
        height=400, width=1000, **LAYOUT,
    )
    path = os.path.join(OUT_DIR, 'serie_completa.png')
    fig.write_image(path, scale=2)
    print(f'Salvo: {path}')


def gera_sazonalidade(diario):
    d = diario.copy()
    d['dia_semana'] = d['Date'].dt.day_name()
    ordem = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    nomes_pt = ['Seg', 'Ter', 'Qua', 'Qui', 'Sex', 'Sáb', 'Dom']
    media_dia = d.groupby('dia_semana')['vendas'].mean().reindex(ordem)

    fig = go.Figure(go.Bar(
        x=nomes_pt, y=media_dia.values,
        marker_color=['#4f46e5'] * 6 + ['#ef4444'],
        text=[f'R$ {v/1e6:.1f}M' for v in media_dia.values],
        textposition='outside',
    ))
    fig.update_layout(
        title='Vendas Médias por Dia da Semana  (domingo = maioria das lojas fechada)',
        yaxis=dict(tickprefix='R$ '),
        height=400, width=800, **LAYOUT,
    )
    path = os.path.join(OUT_DIR, 'sazonalidade_semanal.png')
    fig.write_image(path, scale=2)
    print(f'Salvo: {path}')


def gera_comparacao_modelos(diario):
    serie = diario[['Date', 'vendas']].rename(columns={'Date': 'ds', 'vendas': 'y'})
    treino = serie.iloc[:-HORIZONTE].copy()
    teste = serie.iloc[-HORIZONTE:].copy()

    # Prophet
    from prophet import Prophet
    from prophet.make_holidays import make_holidays_df
    feriados = make_holidays_df(year_list=[2013, 2014, 2015, 2016], country='DE')
    modelo_prophet = Prophet(
        holidays=feriados, yearly_seasonality=True, weekly_seasonality=True,
        daily_seasonality=False, changepoint_prior_scale=0.5,
    )
    modelo_prophet.fit(treino)
    futuro = modelo_prophet.make_future_dataframe(periods=HORIZONTE)
    previsao = modelo_prophet.predict(futuro)
    pred_prophet = previsao.set_index('ds').loc[teste['ds'], 'yhat'].values

    # SARIMA
    import pmdarima as pm
    serie_treino = treino.set_index('ds')['y']
    modelo_arima = pm.auto_arima(
        serie_treino, seasonal=True, m=7, stepwise=True,
        suppress_warnings=True, error_action='ignore',
    )
    pred_arima = np.asarray(modelo_arima.predict(n_periods=HORIZONTE))

    y_real = teste['y'].values
    mask_normal = teste['ds'].dt.day_name().values != 'Sunday'

    def metricas(pred):
        mae = mean_absolute_error(y_real, pred)
        rmse = np.sqrt(mean_squared_error(y_real, pred))
        mape = np.mean(np.abs((y_real[mask_normal] - pred[mask_normal]) / y_real[mask_normal])) * 100
        return mae, rmse, mape

    mae_p, rmse_p, mape_p = metricas(pred_prophet)
    mae_a, rmse_a, mape_a = metricas(pred_arima)

    # Gráfico de comparação
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=teste['ds'], y=y_real, name='Real',
                              line=dict(color='#1a1a2e', width=2.5)))
    fig.add_trace(go.Scatter(x=teste['ds'], y=pred_prophet, name='Prophet',
                              line=dict(color='#4f46e5', width=2, dash='dash')))
    fig.add_trace(go.Scatter(x=teste['ds'], y=pred_arima, name='SARIMA',
                              line=dict(color='#22c55e', width=2, dash='dot')))
    fig.update_layout(
        title=f'Previsão vs. Real — Últimos {HORIZONTE} dias  (Prophet vs. SARIMA)',
        yaxis=dict(tickprefix='R$ '),
        height=450, width=1100,
        legend=dict(orientation='h', yanchor='bottom', y=1.0, xanchor='center', x=0.5),
        **{k: v for k, v in LAYOUT.items() if k != 'margin'},
        margin=dict(l=50, r=40, t=90, b=40),
    )
    path = os.path.join(OUT_DIR, 'comparacao_modelos.png')
    fig.write_image(path, scale=2)
    print(f'Salvo: {path}')

    return dict(mae_prophet=mae_p, rmse_prophet=rmse_p, mape_prophet=mape_p,
                mae_arima=mae_a, rmse_arima=rmse_a, mape_arima=mape_a)


if __name__ == '__main__':
    print('Gerando imagens…')
    diario = carregar_dados()
    gera_serie_completa(diario)
    gera_sazonalidade(diario)
    metricas = gera_comparacao_modelos(diario)
    print('\nMétricas finais:')
    for k, v in metricas.items():
        print(f'  {k}: {v:,.2f}')
    print('\nConcluído! Imagens salvas em images/')

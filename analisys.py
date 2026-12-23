import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
import seaborn as sns
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from scipy.stats import pearsonr
from statsmodels.tsa.seasonal import STL
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
# Импорт для теста Грейнджера
from statsmodels.tsa.stattools import grangercausalitytests

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.preprocessing import StandardScaler
import itertools
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.api import VAR

df = pd.read_csv("merged_traffic_and_sentiment-with_avg.csv", parse_dates=['date'])
df['date'] = pd.to_datetime(df['date'])


def diff_lenta_sentiment():
    """
    --------дифференцирование тональности ленты -----------------------
    """
    df['lenta_text_sentiment_diff'] = df['lenta_text_sentiment'].diff()

    # --------дифференцирование пассажиропотока - ----------------------
    df['Passengers_thousands_diff'] = df['Passengers_thousands'].diff(12)
    df['Passengers_International_diff'] = df['Passengers_International'].diff(12)
    df['Passengers_Domestic_diff'] = df['Passengers_Domestic'].diff(12)

    df.to_csv("merged_traffic_and_sentiment-with_avg.csv", index=False)


# Функция для теста ADF и компактного вывода
def adf_test(series, name):
    result = adfuller(series.dropna())
    print(f"{name}: p-value={result[1]:.4f} -> {'стационарен' if result[1] < 0.05 else 'нестационарен'}")


def lenta_detrend():
    """
    --------детрендинг ленты, но его не используем -----------------------
    """
    window = 3  # например, годовое сглаживание
    df['lenta_trend'] = df['lenta_sentiment'].rolling(window=window, center=True).mean()
    df['lenta_detrended'] = df['lenta_sentiment'] - df['lenta_trend']


def lenta_diff_graph():
    """
    --------график рядов ленты после и до дифференцирования -----------------------
    """
    plt.figure(figsize=(12, 6))
    plt.plot(df['month'], df['lenta_sentiment'], label='Тональность Lenta.ru', marker='o')
    plt.plot(df['month'], df['lenta_sentiment_diff'], label='Тональность Lenta.ru (после дифференцирования)',
             marker='o')
    plt.title("Средняя тональность по месяцам")
    plt.ylabel("Среднее значение тональности")
    plt.xlabel('Месяц')
    plt.xticks(rotation=90)
    plt.grid()
    plt.tight_layout()
    plt.legend()
    plt.show()


def stat_check():
    """
    --------проверка рядов на стационарность -----------------------
    """
    # adf_test(df['lenta_text_sentiment_diff'], 'Lenta Text Sentiment Diff')
    # Проверяем все ряды
    adf_test(df['Passengers_thousands'], 'Passengers')
    adf_test(df['Passengers_International'], 'Passengers International')
    adf_test(df['Passengers_Domestic'], 'Passengers Domestic')
    adf_test(df['lenta_title_sentiment'], 'Lenta Title Sentiment')
    adf_test(df['lenta_text_sentiment'], 'Lenta Text Sentiment')
    # adf_test(df['lenta_sentiment'], 'Lenta Sentiment')
    adf_test(df['ato_title_sentiment'], 'ATO Title Sentiment')
    adf_test(df['ato_text_sentiment'], 'ATO Text Sentiment')
    # adf_test(df['ato_sentiment'], 'ATO Sentiment')
    adf_test(df['a21_title_sentiment'], 'Aviation21 Title Sentiment')
    adf_test(df['a21_text_sentiment'], 'Aviation21 Text Sentiment')
    # adf_test(df['a21_sentiment'], 'Aviation21 Sentiment')


# stat_check()


def pass_diff_graph():
    """
    --------график рядов пассажиропотока после и до дифференцирования -----------------------
    """
    plt.figure(figsize=(12, 6))
    plt.plot(df['month'], df['Passengers_thousands'], label='Общий', marker='o')
    plt.plot(df['month'], df['Passengers_thousands_diff'], label='Общий (после дифференцирования)',
             marker='o')
    plt.plot(df['month'], df['Passengers_International'], label='Внешний', marker='o')
    plt.plot(df['month'], df['Passengers_International_diff'], label='Внешний (после дифференцирования)',
             marker='o')
    plt.plot(df['month'], df['Passengers_Domestic'], label='Внутренний', marker='o')
    plt.plot(df['month'], df['Passengers_Domestic_diff'], label='Внутренний (после дифференцирования)', marker='o')
    plt.title("Пассажиропоток")
    plt.ylabel("Тысяч пассажиров")
    plt.xlabel('Месяц')
    plt.xticks(rotation=90)
    plt.grid()
    plt.tight_layout()
    plt.legend()
    plt.show()


def acf_pacf():
    pass_cols = {
        # 'Общий пассажиропоток (STL-остатки)': 'Passengers_thousands_resid',
        # 'Внутренний пассажиропоток (STL-остатки)': 'Passengers_Domestic_resid',
        # 'Международный пассажиропоток (STL-остатки)': 'Passengers_International_resid',
        # 'Общий пассажиропоток (дифференцированный)': 'Passengers_thousands_diff',
        # 'Внутренний пассажиропоток (дифференцированный)': 'Passengers_Domestic_diff',
        # 'Международный пассажиропоток (дифференцированный)': 'Passengers_International_diff',
        'Общий пассажиропоток': 'Passengers_thousands',
        # 'Внутренний пассажиропоток': 'Passengers_Domestic',
        # 'Международный пассажиропоток': 'Passengers_International'
    }
    # pass_cols = ['Passengers_thousands', 'Passengers_International', 'Passengers_Domestic']

    # Построим ACF и PACF для каждого остатка отдельно
    for name, col in pass_cols.items():
        plt.figure(figsize=(14, 5))

        plt.subplot(1, 2, 1)
        plot_acf(df[col], lags=24, zero=False, ax=plt.gca())
        plt.title(f'ACF: {name}')

        plt.subplot(1, 2, 2)
        plot_pacf(df[col], lags=24, zero=False, ax=plt.gca(), method='ywm')
        plt.title(f'PACF: {name}')

        plt.tight_layout()
        plt.show()


# acf_pacf()

def corr_pearson():
    """
     --------корреляция пирсона -----------------------
     """
    df_stationary = df.dropna()

    # Рассчитаем корреляции Пирсона при лаге 0
    results_corr = []

    for col in ['lenta_sentiment', 'lenta_text_sentiment_diff', 'lenta_text_sentiment', 'lenta_title_sentiment',
                'ato_sentiment', 'ato_title_sentiment', 'ato_text_sentiment', 'a21_sentiment', 'a21_text_sentiment',
                'a21_title_sentiment']:
        r, p = pearsonr(df_stationary['Passengers_thousands_diff'], df_stationary[col])
        results_corr.append({
            'target': 'Passengers_thousands_diff',
            'sentiment': col,
            'r': r,
            'p': p
        })

    for col in ['lenta_sentiment', 'lenta_text_sentiment_diff', 'lenta_text_sentiment', 'lenta_title_sentiment',
                'ato_sentiment', 'ato_title_sentiment', 'ato_text_sentiment', 'a21_sentiment', 'a21_text_sentiment',
                'a21_title_sentiment']:
        r, p = pearsonr(df_stationary['Passengers_International_diff'], df_stationary[col])
        results_corr.append({
            'target': 'Passengers_International_diff',
            'sentiment': col,
            'r': r,
            'p': p
        })

    for col in ['lenta_sentiment', 'lenta_text_sentiment_diff', 'lenta_text_sentiment', 'lenta_title_sentiment',
                'ato_sentiment', 'ato_title_sentiment', 'ato_text_sentiment', 'a21_sentiment', 'a21_text_sentiment',
                'a21_title_sentiment']:
        r, p = pearsonr(df_stationary['Passengers_Domestic_diff'], df_stationary[col])
        results_corr.append({
            'target': 'Passengers_Domestic_diff',
            'sentiment': col,
            'r': r,
            'p': p
        })

    results_corr_df = pd.DataFrame(results_corr)
    results_corr_df.to_csv('corr_results_diff.csv', index=False)

    for item in results_corr:
        print(f"{item['target']} - {item['sentiment']}: Pearson r = {item['r']:.3f}, p-value = {item['p']:.4f}")


# corr_pearson()


def cross_corr():
    """
    --------кросc корреляция-----------------------
    """

    # Убираем пропуски для аккуратной работы
    df_full_clean = df.dropna()

    # Определяем пары: отдельно текст, отдельно заголовок, отдельно общий индекс для каждого источника
    pairs_full = {
        'Lenta text diff': 'lenta_text_sentiment_diff',
        # 'Lenta text': 'lenta_text_sentiment',
        'Lenta title': 'lenta_title_sentiment',
        # 'Lenta avg': 'lenta_sentiment',
        'ATO text': 'ato_text_sentiment',
        'ATO title': 'ato_title_sentiment',
        # 'ATO avg': 'ato_sentiment',
        'A21 text': 'a21_text_sentiment',
        'A21 title': 'a21_title_sentiment',
        # 'A21 avg': 'a21_sentiment'
    }

    # Добавляем внутр. и внеш. перевозки
    targets = {
        'Passengers total': 'Passengers_thousands',
        'Passengers domestic': 'Passengers_Domestic',
        'Passengers international': 'Passengers_International',
        'Passengers total Diff': 'Passengers_thousands_diff',
        'Passengers domestic Diff': 'Passengers_Domestic_diff',
        'Passengers international Diff': 'Passengers_International_diff'
    }

    # Кросс-корреляции для всех пар
    max_lag = 6
    cross_results_all = []

    for target_name, target_col in targets.items():
        if target_col not in df_full_clean.columns:
            continue
        for name, sentiment_column in pairs_full.items():
            for lag in range(0, max_lag + 1):
                shifted = df_full_clean[sentiment_column].shift(lag)
                corr = df_full_clean[target_col].corr(shifted)
                cross_results_all.append({
                    'target': target_name,
                    'sentiment': name,
                    'lag': lag,
                    'correlation': corr
                })

    # В датафрейм
    cross_results_df = pd.DataFrame(cross_results_all)
    # Сохраняем в CSV
    output_path = 'assets/correlation/cross_correlation_results.csv'
    cross_results_df.to_csv(output_path, index=False)

    # Собираем пики по модулю корреляции
    cross_results_df['abs_corr'] = cross_results_df['correlation'].abs()
    peak_table = cross_results_df.loc[cross_results_df.groupby(['target', 'sentiment'])['abs_corr'].idxmax()]
    peak_table = peak_table[['target', 'sentiment', 'lag', 'correlation']]

    peak_output_path = 'assets/correlation/cross_correlation_peaks.csv'
    peak_table.to_csv(peak_output_path, index=False)

    # Построим более детальные графики по каждому target и по каждому источнику внутри
    for target in targets.keys():
        plt.figure(figsize=(12, 8))
        for i, source in enumerate(['Lenta', 'ATO', 'A21']):
            plt.subplot(3, 1, i + 1)
            subset = cross_results_df[
                (cross_results_df['target'] == target) & (cross_results_df['sentiment'].str.startswith(source))
                ]
            for sentiment in subset['sentiment'].unique():
                sentiment_data = subset[subset['sentiment'] == sentiment]
                plt.plot(sentiment_data['lag'], sentiment_data['correlation'], label=sentiment)
            plt.title(f'Cross-correlation: {source} - {target}')
            plt.xlabel('Lag (months)')
            plt.ylabel('Correlation')
            plt.legend()
            plt.grid()
        plt.tight_layout()
        plt.show()


# cross_corr()


def stl_2014_2025():
    """
    --------stl разложенеи  -----------------------
    """

    df_traffic = pd.read_excel("assets/traffic/traffic_2014_2025.xlsx")
    df_traffic['date'] = pd.to_datetime(df_traffic['date'])
    df_traffic_clean = df_traffic.dropna()

    # Декомпозиция по общему пассажиропотоку на полном ряде
    series_total = df_traffic_clean.set_index('date')['Passengers_thousands']
    stl_total = STL(series_total, period=12, seasonal=13, robust=True)
    res_total = stl_total.fit()
    df_traffic_clean['Passengers_thousands_resid'] = res_total.resid.values

    # Декомпозиция по внутренним
    series_domestic = df_traffic_clean.set_index('date')['Passengers_Domestic']
    stl_domestic = STL(series_domestic, period=12, seasonal=13, robust=True)
    res_domestic = stl_domestic.fit()
    df_traffic_clean['Passengers_Domestic_resid'] = res_domestic.resid.values

    # Декомпозиция по международным
    series_international = df_traffic_clean.set_index('date')['Passengers_International']
    stl_international = STL(series_international, period=12, seasonal=13, robust=True)
    res_international = stl_international.fit()
    df_traffic_clean['Passengers_International_resid'] = res_international.resid.values

    # Сохраним итоговый файл с остатками
    output_full_stl_path = 'assets/traffic/traffic_2014_2025_with_stl_residuals.csv'
    df_traffic_clean.to_csv(output_full_stl_path, index=False)


df_traffic_resid = pd.read_csv("assets/traffic/traffic_2014_2025_with_stl_residuals.csv", parse_dates=['date'])

df_merged = pd.merge(df, df_traffic_resid[[
    'Passengers_thousands_resid', 'Passengers_Domestic_resid', 'Passengers_International_resid', 'date']], on='date',
                     how='inner')
sentiment_cols = [
    'lenta_text_sentiment', 'lenta_text_sentiment_diff', 'lenta_title_sentiment', 'lenta_sentiment',
    'ato_text_sentiment', 'ato_title_sentiment', 'ato_sentiment',
    'a21_text_sentiment', 'a21_title_sentiment', 'a21_sentiment'
]
for col in sentiment_cols:
    df_merged[f"{col}_lag1"] = df_merged[col].shift(1)
    df_merged[f"{col}_lag2"] = df_merged[col].shift(2)
    df_merged[f"{col}_lag3"] = df_merged[col].shift(3)
    df_merged[f"{col}_lag4"] = df_merged[col].shift(4)

df_merged.to_csv("merged_traffic_and_sentiment-with_avg-and-pass-resid.csv", index=False)


# adf_test(df_merged['Passengers_thousands_resid'], 'Passengers Resid')
# adf_test(df_merged['Passengers_International_resid'], 'Passengers International Resid')
# adf_test(df_merged['Passengers_Domestic_resid'], 'Passengers Domestic Resid')

# adf_test(df_merged['Passengers_thousands'].diff(12), 'Passengers Diff')
# adf_test(df_merged['Passengers_International_diff'], 'Passengers International Diff')
# adf_test(df_merged['Passengers_Domestic_diff'], 'Passengers Domestic Diff')


def resid_graphics():
    """
    остатки графики
    """
    adf_test(df_merged['Passengers_thousands_resid'], 'Passengers')
    adf_test(df_merged['Passengers_International_resid'], 'Passengers International')
    adf_test(df_merged['Passengers_Domestic_resid'], 'Passengers Domestic')

    plt.figure(figsize=(12, 6))
    plt.plot(df_merged['date'], df_merged['Passengers_thousands_resid'],
             label='Остатки общего пассажиропотока',
             marker='o')
    # plt.plot(df_merged['month'], df_merged['Passengers_thousands_diff'], label='Дифференцированный общий пассажиропоток',
    #          marker='o')

    plt.plot(df_merged['date'], df_merged['Passengers_International_resid'],
             label='Остатки внешнего пассажиропотока',
             marker='o')
    # plt.plot(df_merged['month'], df_merged['Passengers_International_diff'],
    #          label='Дифференцированный внешний пассажиропоток', marker='o')

    plt.plot(df_merged['date'], df_merged['Passengers_Domestic_resid'],
             label='Остатки внутреннего пассажиропотока',
             marker='o')
    # plt.plot(df_merged['month'], df_merged['Passengers_Domestic_diff'],
    #          label='Дифференцированный внутренний пассажиропоток', marker='o')
    plt.title("Остатки пассажиропотока")
    plt.ylabel("Тысяч пассажиров")
    plt.xlabel('Месяц')

    # Вот здесь управление осью X
    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.MonthLocator())  # каждый месяц
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))  # формат например: Jan 2023

    plt.xticks(rotation=90)
    plt.grid()
    plt.tight_layout()
    plt.legend()
    plt.show()


# resid_graphics()


def corr_pearson_stl():
    """
     --------корреляция пирсона -----------------------
     """
    df_stationary = df_merged.dropna()

    # Рассчитаем корреляции Пирсона при лаге 0
    results_corr = []

    for col in ['lenta_sentiment', 'lenta_text_sentiment_diff', 'lenta_text_sentiment', 'lenta_title_sentiment',
                'ato_sentiment', 'ato_title_sentiment', 'ato_text_sentiment', 'a21_sentiment', 'a21_text_sentiment',
                'a21_title_sentiment']:
        r, p = pearsonr(df_stationary['Passengers_thousands_resid'], df_stationary[col])
        results_corr.append({
            'target': 'Passengers_thousands_resid',
            'sentiment': col,
            'r': r,
            'p': p
        })

    for col in ['lenta_sentiment', 'lenta_text_sentiment_diff', 'lenta_text_sentiment', 'lenta_title_sentiment',
                'ato_sentiment', 'ato_title_sentiment', 'ato_text_sentiment', 'a21_sentiment', 'a21_text_sentiment',
                'a21_title_sentiment']:
        r, p = pearsonr(df_stationary['Passengers_International_resid'], df_stationary[col])
        results_corr.append({
            'target': 'Passengers_International_resid',
            'sentiment': col,
            'r': r,
            'p': p
        })

    for col in ['lenta_sentiment', 'lenta_text_sentiment_diff', 'lenta_text_sentiment', 'lenta_title_sentiment',
                'ato_sentiment', 'ato_title_sentiment', 'ato_text_sentiment', 'a21_sentiment', 'a21_text_sentiment',
                'a21_title_sentiment']:
        r, p = pearsonr(df_stationary['Passengers_Domestic_resid'], df_stationary[col])
        results_corr.append({
            'target': 'Passengers_Domestic_resid',
            'sentiment': col,
            'r': r,
            'p': p
        })

    results_corr_df = pd.DataFrame(results_corr)
    results_corr_df.to_csv('corr_results_stl.csv', index=False)

    for item in results_corr:
        print(f"{item['target']} - {item['sentiment']}: Pearson r = {item['r']:.3f}, p-value = {item['p']:.4f}")


def cross_corr_stl():
    """
    --------кросc корреляция-----------------------
    """

    # Убираем пропуски для аккуратной работы
    df_full_clean = df_merged.dropna()

    # Определяем пары: отдельно текст, отдельно заголовок, отдельно общий индекс для каждого источника
    pairs_full = {
        'Lenta тексты (дифф.)': 'lenta_text_sentiment_diff',
        'Lenta тексты': 'lenta_text_sentiment',
        'Lenta заголовки': 'lenta_title_sentiment',
        # 'Lenta avg': 'lenta_sentiment',
        'ATO тексты': 'ato_text_sentiment',
        'ATO заголовки': 'ato_title_sentiment',
        # 'ATO avg': 'ato_sentiment',
        'Авиация России тексты': 'a21_text_sentiment',
        'Авиация России заголовки': 'a21_title_sentiment',
        # 'A21 avg': 'a21_sentiment'
    }

    # Добавляем внутр. и внеш. перевозки
    targets = {
        'Общий пассажиропоток (STL-остатки)': 'Passengers_thousands_resid',
        'Внутренний пассажиропоток (STL-остатки)': 'Passengers_Domestic_resid',
        'Международный пассажиропоток (STL-остатки)': 'Passengers_International_resid',
        'Общий пассажиропоток (дифференцированный)': 'Passengers_thousands_diff',
        'Внутренний пассажиропоток (дифференцированный)': 'Passengers_Domestic_diff',
        'Международный пассажиропоток (дифференцированный)': 'Passengers_International_diff'
    }

    # Кросс-корреляции для всех пар
    max_lag = 6
    cross_results_all = []

    for target_name, target_col in targets.items():
        if target_col not in df_full_clean.columns:
            continue
        for name, sentiment_column in pairs_full.items():
            for lag in range(0, max_lag + 1):
                shifted = df_full_clean[sentiment_column].shift(lag)
                corr = df_full_clean[target_col].corr(shifted)
                cross_results_all.append({
                    'target': target_name,
                    'sentiment': name,
                    'lag': lag,
                    'correlation': corr
                })

    # В датафрейм
    cross_results_df = pd.DataFrame(cross_results_all)

    # Сохраняем в CSV
    output_path = 'assets/correlation/cross_correlation_results_stl.csv'
    # cross_results_df.to_csv(output_path, index=False)

    # Собираем пики по модулю корреляции
    cross_results_df['abs_corr'] = cross_results_df['correlation'].abs()
    peak_table = cross_results_df.loc[cross_results_df.groupby(['target', 'sentiment'])['abs_corr'].idxmax()]
    peak_table = peak_table[['target', 'sentiment', 'lag', 'correlation']]

    peak_output_path = 'assets/correlation/cross_correlation_stl_peaks.csv'
    peak_table.to_csv(peak_output_path, index=False)

    # Построим более детальные графики по каждому target и по каждому источнику внутри
    for target in targets.keys():
        plt.figure(figsize=(20, 12))
        for i, source in enumerate(['Lenta', 'ATO', 'Авиация России']):
            plt.subplot(3, 1, i + 1)
            subset = cross_results_df[
                (cross_results_df['target'] == target) & (cross_results_df['sentiment'].str.startswith(source))
                ]
            for sentiment in subset['sentiment'].unique():
                sentiment_data = subset[subset['sentiment'] == sentiment]
                plt.plot(sentiment_data['lag'], sentiment_data['correlation'], label=sentiment)
            plt.title(f'Кросс-корреляция: {source} - {target}', fontsize=16)
            plt.xlabel('Смещение (месяцев)')
            plt.ylabel('Коэф. корреляции')
            plt.legend()
            plt.grid()
        plt.savefig(f"assets/images/plots/cross-corr-{target}.png")
        plt.tight_layout()
        plt.show()


# cross_corr_stl()


def acf_pacf_stl():
    residual_cols = {
        # 'Общий пассажиропоток (STL-остатки)': 'Passengers_thousands_resid',
        # 'Внутренний пассажиропоток (STL-остатки)': 'Passengers_Domestic_resid',
        # 'Международный пассажиропоток (STL-остатки)': 'Passengers_International_resid',
        # 'Общий пассажиропоток (дифференцированный)': 'Passengers_thousands_diff',
        # 'Внутренний пассажиропоток (дифференцированный)': 'Passengers_Domestic_diff',
        # 'Международный пассажиропоток (дифференцированный)': 'Passengers_International_diff',
        'Общий пассажиропоток': 'Passengers_thousands',
        # 'Внутренний пассажиропоток': 'Passengers_Domestic',
        # 'Международный пассажиропоток': 'Passengers_International'
    }

    # residual_cols = ['Passengers_thousands_diff', 'Passengers_International_diff', 'Passengers_Domestic_diff']

    df_clean = df_merged.dropna()

    # Построим ACF и PACF для каждого остатка отдельно
    for resid_name, resid_col in residual_cols.items():
        plt.figure(figsize=(14, 5))

        plt.subplot(1, 2, 1)
        plot_acf(df_clean[resid_col], lags=24, zero=False, ax=plt.gca())
        plt.title(f'ACF: {resid_name}')

        plt.subplot(1, 2, 2)
        plot_pacf(df_clean[resid_col], lags=24, zero=False, ax=plt.gca(), method='ywm')
        plt.title(f'PACF: {resid_name}')

        plt.tight_layout()
        plt.show()


# acf_pacf_stl()


def grangercausality_tests_stl_diff():
    # Определяем колонки

    sentiment_cols = [
        'lenta_text_sentiment_diff', 'lenta_title_sentiment',
        'ato_text_sentiment', 'ato_title_sentiment',
        'a21_text_sentiment', 'a21_title_sentiment',

        # 'lenta_text_sentiment_diff_lag1', 'lenta_title_sentiment_lag1',
        # 'ato_text_sentiment_lag1', 'ato_title_sentiment_lag1',
        # 'a21_text_sentiment_lag1', 'a21_title_sentiment_lag1',
        #
        # 'lenta_text_sentiment_diff_lag2', 'lenta_title_sentiment_lag2',
        # 'ato_text_sentiment_lag2', 'ato_title_sentiment_lag2',
        # 'a21_text_sentiment_lag2', 'a21_title_sentiment_lag2',
        #
        # 'lenta_text_sentiment_diff_lag3', 'lenta_title_sentiment_lag3',
        # 'ato_text_sentiment_lag3', 'ato_title_sentiment_lag3',
        # 'a21_text_sentiment_lag3', 'a21_title_sentiment_lag3',
        #
        # 'lenta_text_sentiment_diff_lag4', 'lenta_title_sentiment_lag4',
        # 'ato_text_sentiment_lag4', 'ato_title_sentiment_lag4',
        # 'a21_text_sentiment_lag4', 'a21_title_sentiment_lag4'
    ]

    residual_cols = [
        'Passengers_thousands_resid',
        'Passengers_Domestic_resid',
        'Passengers_International_resid',
        'Passengers_thousands_diff',
        'Passengers_Domestic_diff',
        'Passengers_International_diff'
    ]

    granger_pairs = []

    for pass_col in residual_cols:
        for sentiment_col in sentiment_cols:
            granger_pairs.append((pass_col, sentiment_col))

    # Удаляем строки с пропусками
    all_cols = residual_cols + sentiment_cols
    df_clean = df_merged.dropna(subset=all_cols)

    # Пары для анализа
    # granger_pairs = [
    #     ('Passengers_thousands_resid', 'lenta_text_sentiment'),
    #     ('Passengers_thousands_resid', 'lenta_text_sentiment_diff'),
    #     ('Passengers_thousands_resid', 'lenta_sentiment'),
    #     ('Passengers_thousands_resid', 'lenta_title_sentiment'),
    #     ('Passengers_Domestic_resid', 'lenta_text_sentiment'),
    #     ('Passengers_Domestic_resid', 'lenta_text_sentiment_diff'),
    #     ('Passengers_Domestic_resid', 'lenta_sentiment'),
    #     ('Passengers_Domestic_resid', 'lenta_title_sentiment'),
    #     ('Passengers_International_resid', 'lenta_text_sentiment'),
    #     ('Passengers_International_resid', 'lenta_text_sentiment_diff'),
    #     ('Passengers_International_resid', 'lenta_sentiment'),
    #     ('Passengers_International_resid', 'lenta_title_sentiment'),
    #     ('Passengers_thousands_resid', 'ato_sentiment'),
    #     ('Passengers_thousands_resid', 'ato_text_sentiment'),
    #     ('Passengers_thousands_resid', 'ato_title_sentiment'),
    #     ('Passengers_Domestic_resid', 'ato_sentiment'),
    #     ('Passengers_Domestic_resid', 'ato_text_sentiment'),
    #     ('Passengers_Domestic_resid', 'ato_title_sentiment'),
    #     ('Passengers_International_resid', 'ato_sentiment'),
    #     ('Passengers_International_resid', 'ato_text_sentiment'),
    #     ('Passengers_International_resid', 'ato_title_sentiment'),
    #     ('Passengers_thousands_resid', 'a21_sentiment'),
    #     ('Passengers_thousands_resid', 'a21_text_sentiment'),
    #     ('Passengers_thousands_resid', 'a21_title_sentiment'),
    #     ('Passengers_Domestic_resid', 'a21_sentiment'),
    #     ('Passengers_Domestic_resid', 'a21_text_sentiment'),
    #     ('Passengers_Domestic_resid', 'a21_title_sentiment'),
    #     ('Passengers_International_resid', 'a21_sentiment'),
    #     ('Passengers_International_resid', 'a21_text_sentiment'),
    #     ('Passengers_International_resid', 'a21_title_sentiment'),
    # ]
    # granger_pairs = [
    #     ('Passengers_thousands_diff', 'lenta_text_sentiment'),
    #     ('Passengers_thousands_diff', 'lenta_text_sentiment_diff'),
    #     ('Passengers_thousands_diff', 'lenta_sentiment'),
    #     ('Passengers_thousands_diff', 'lenta_title_sentiment'),
    #     ('Passengers_Domestic_diff', 'lenta_text_sentiment'),
    #     ('Passengers_Domestic_diff', 'lenta_text_sentiment_diff'),
    #     ('Passengers_Domestic_diff', 'lenta_sentiment'),
    #     ('Passengers_Domestic_diff', 'lenta_title_sentiment'),
    #     ('Passengers_International_diff', 'lenta_text_sentiment'),
    #     ('Passengers_International_diff', 'lenta_text_sentiment_diff'),
    #     ('Passengers_International_diff', 'lenta_sentiment'),
    #     ('Passengers_International_diff', 'lenta_title_sentiment'),
    #     ('Passengers_thousands_diff', 'ato_sentiment'),
    #     ('Passengers_thousands_diff', 'ato_text_sentiment'),
    #     ('Passengers_thousands_diff', 'ato_title_sentiment'),
    #     ('Passengers_Domestic_diff', 'ato_sentiment'),
    #     ('Passengers_Domestic_diff', 'ato_text_sentiment'),
    #     ('Passengers_Domestic_diff', 'ato_title_sentiment'),
    #     ('Passengers_International_diff', 'ato_sentiment'),
    #     ('Passengers_International_diff', 'ato_text_sentiment'),
    #     ('Passengers_International_diff', 'ato_title_sentiment'),
    #     ('Passengers_thousands_diff', 'a21_sentiment'),
    #     ('Passengers_thousands_diff', 'a21_text_sentiment'),
    #     ('Passengers_thousands_diff', 'a21_title_sentiment'),
    #     ('Passengers_Domestic_diff', 'a21_sentiment'),
    #     ('Passengers_Domestic_diff', 'a21_text_sentiment'),
    #     ('Passengers_Domestic_diff', 'a21_title_sentiment'),
    #     ('Passengers_International_diff', 'a21_sentiment'),
    #     ('Passengers_International_diff', 'a21_text_sentiment'),
    #     ('Passengers_International_diff', 'a21_title_sentiment'),
    # ]

    max_lag = 6
    granger_results = []

    for resid_col, sent_col in granger_pairs:
        sub_df = df_clean[[resid_col, sent_col]].dropna()
        sub_df_reverse = df_clean[[sent_col, resid_col]].dropna()
        test_result = grangercausalitytests(sub_df, maxlag=max_lag)
        test_result_reverse = grangercausalitytests(sub_df_reverse, maxlag=max_lag)

        for lag in range(1, max_lag + 1):
            p_value = test_result[lag][0]['ssr_ftest'][1]
            p_value_reverse = test_result_reverse[lag][0]['ssr_ftest'][1]
            f_test = test_result[lag][0]['ssr_ftest'][0]
            granger_results.append({
                'residual': resid_col,
                'sentiment': sent_col,
                'lag': lag,
                'f_test': f_test,
                'p_value': p_value,
                'p_value_reverse': p_value_reverse,
            })

    # Результаты в датафрейм
    granger_results_df = pd.DataFrame(granger_results)

    # Фильтруем значимые результаты
    significant = granger_results_df[granger_results_df['p_value'] < 0.05]

    # Создаем тепловую карту p-value по (residual, sentiment) и лагу
    pivot_df = granger_results_df.pivot_table(
        index=['residual', 'sentiment'],
        columns='lag',
        values='p_value'
    )

    # Визуализация
    plt.figure(figsize=(16, 12))
    sns.heatmap(pivot_df, annot=True, fmt=".3f", cmap="coolwarm_r", cbar_kws={'label': 'p-value'})
    plt.title("Тест Грейнджера: p-value по лага и парам переменных")
    plt.ylabel("Пара: пассажиропоток ~ тональность")
    plt.xlabel("Лаг")
    plt.tight_layout()
    plt.show()

    # granger_results_df.to_csv("granger_results_resid.csv", index=False)
    granger_results_df.to_csv("granger_results_all_reverse.csv", index=False)
    # granger_results_df.to_csv("granger_results_ato_diff.csv", index=False)
    # granger_results_df.to_csv("granger_results_a21_diff.csv", index=False)


# grangercausality_tests_stl_diff()


def arimax():
    """ Заготовка для ARIMAX анализа на твоих данных"""

    sentiment_cols = [
        'lenta_title_sentiment',
        'ato_text_sentiment',
        'a21_text_sentiment', 'a21_title_sentiment',
    ]

    sentiment_cols_lag1 = [
        'lenta_title_sentiment_lag1',
        'ato_text_sentiment_lag1',
        'a21_text_sentiment_lag1',
        'a21_title_sentiment_lag1',
    ]

    sentiment_cols_lag2 = [
        'lenta_title_sentiment_lag2',
        'ato_text_sentiment_lag2',
        'a21_text_sentiment_lag2', 'a21_title_sentiment_lag2',
    ]

    residual_cols = [
        'Passengers_thousands',
        'Passengers_thousands_diff',
        'Passengers_thousands_resid',
        'Passengers_Domestic',
        'Passengers_International'
    ]

    # Удаляем строки с пропусками
    all_cols = residual_cols + sentiment_cols + sentiment_cols_lag1 + sentiment_cols_lag2
    df_full_clean = df_merged.dropna(subset=all_cols)

    # Формируем экзогенные переменные (тональности)

    exog_vars = ['lenta_text_sentiment_diff_lag1', 'lenta_title_sentiment_lag1', 'ato_text_sentiment_lag1',
                 'ato_title_sentiment_lag1',
                 'a21_text_sentiment_lag1', 'a21_title_sentiment_lag1']

    # exog_vars = sentiment_cols_lag1
    exog_vars = ['lenta_title_sentiment_lag2',
                 'ato_text_sentiment_lag2', 'a21_text_sentiment_lag1',
                 'a21_title_sentiment_lag1', ]

    # Масштабируем экзогенные переменные (обычно помогает стабильности модели)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_full_clean[exog_vars])
    X_scaled = pd.DataFrame(X_scaled, columns=exog_vars, index=df_full_clean.index)

    # Целевая переменная — пассажиропоток
    y = df_full_clean['Passengers_Domestic'].values
    warnings.filterwarnings("ignore")

    """подбор параметров"""
    # p = q = range(1, 5)
    # d = d_s = range(1, 3)
    # p_s = q_s = range(1, 4)
    # s = range(12, 13)
    #
    # pdq = list(itertools.product(p, d, q))
    # pdq_s = list(itertools.product(p_s, d_s, q_s, s))
    #
    # best_aic = float("inf")
    # best_order = None
    # best_order_s = None
    #
    # for param in pdq:
    #     for param_s in pdq_s:
    #         try:
    #             model = SARIMAX(y, order=param, seasonal_order=param_s)
    #             result = model.fit(disp=False)
    #             if result.aic < best_aic:
    #                 best_aic = result.aic
    #                 best_order = param
    #                 best_order_s = param_s
    #         except:
    #             continue
    #
    # print(f'\nЛучшая модель: ARIMA{best_order}, {best_order_s} AIC={best_aic:.2f}')

    """без обучения"""
    # # diff без новостей
    # y = df_full_clean['Passengers_thousands_diff'].values
    # model = SARIMAX(y, order=(2, 2, 1), )
    #
    # results = model.fit(disp=False)
    # # print(results.summary())
    # fitted_values = results.fittedvalues
    # rmse = np.sqrt(mean_squared_error(y, fitted_values))
    #
    # plt.figure(figsize=(12, 6))
    # plt.plot(df_full_clean['date'], y, label='Дифференцированный пассажиропоток')
    # plt.plot(df_full_clean['date'], fitted_values, label='Прогноз модели')
    # plt.title(f'ARIMA (2, 2, 1) без учета тональности новостей, RMSE={rmse:.2f}')
    # plt.legend()
    # plt.grid()
    # plt.show()
    #
    # # diff с новостями
    # y = df_full_clean['Passengers_thousands_diff'].values
    # model = SARIMAX(y, order=(2, 2, 1), exog=X_scaled)
    #
    # results = model.fit(disp=False)
    # # print(results.summary())
    # fitted_values = results.fittedvalues
    # rmse = np.sqrt(mean_squared_error(y, fitted_values))
    #
    # plt.figure(figsize=(12, 6))
    # plt.plot(df_full_clean['date'], y, label='Дифференцированный пассажиропоток')
    # plt.plot(df_full_clean['date'], fitted_values, label='Прогноз модели')
    # plt.title(f'ARIMAX (2, 2, 1) с учетом тональности новостей, RMSE={rmse:.2f}')
    # plt.legend()
    # plt.grid()
    # plt.show()
    #
    #
    # # stl без новостей
    # y = df_full_clean['Passengers_thousands_resid'].values
    # model = SARIMAX(y, order=(1, 2, 2),)
    #
    # results = model.fit(disp=False)
    # # print(results.summary())
    # fitted_values = results.fittedvalues
    # rmse = np.sqrt(mean_squared_error(y, fitted_values))
    #
    # plt.figure(figsize=(12, 6))
    # plt.plot(df_full_clean['date'], y, label='STL-остатки пассажиропотока')
    # plt.plot(df_full_clean['date'], fitted_values, label='Прогноз модели')
    # plt.title(f'ARIMA (1, 2, 2) без учета тональности новостей, RMSE={rmse:.2f}')
    # plt.legend()
    # plt.grid()
    # plt.show()
    #
    #
    # # stl с новостями
    # y = df_full_clean['Passengers_thousands_resid'].values
    # model = SARIMAX(y, order=(1, 2, 2), exog=X_scaled)
    #
    # results = model.fit(disp=False)
    # # print(results.summary())
    # fitted_values = results.fittedvalues
    # rmse = np.sqrt(mean_squared_error(y, fitted_values))
    #
    # plt.figure(figsize=(12, 6))
    # plt.plot(df_full_clean['date'], y, label='STL-остатки пассажиропотока')
    # plt.plot(df_full_clean['date'], fitted_values, label='Прогноз модели')
    # plt.title(f'ARIMAX (1, 2, 2) с учетом тональности новостей, RMSE={rmse:.2f}')
    # plt.legend()
    # plt.grid()
    # plt.show()

    # исходный без новостей
    y = df_full_clean['Passengers_thousands'].values
    # order = (1, 1, 3)
    # seasonal_order = (2, 2, 1, 12)

    order = (2, 1, 2)
    seasonal_order = (1, 1, 1, 12)

    model = SARIMAX(y, order=order, seasonal_order=seasonal_order)

    results = model.fit(disp=False)
    # print(results.summary())
    fitted_values = results.fittedvalues
    rmse = np.sqrt(mean_squared_error(y, fitted_values))

    plt.figure(figsize=(12, 6))
    plt.plot(df_full_clean['date'], y, label='Общий пассажиропоток')
    plt.plot(df_full_clean['date'], fitted_values, label='Прогноз модели')
    plt.title(f'SARIMA {order} без учета тональности новостей, RMSE={rmse:.2f}')
    plt.legend()
    plt.grid()
    plt.show()
    #
    # исходный с новостями
    y = df_full_clean['Passengers_thousands'].values
    model = SARIMAX(y, order=order, exog=X_scaled, seasonal_order=seasonal_order)

    results = model.fit(disp=False)
    # print(results.summary())
    fitted_values = results.fittedvalues
    rmse = np.sqrt(mean_squared_error(y, fitted_values))

    plt.figure(figsize=(12, 6))
    plt.plot(df_full_clean['date'], y, label='Общий пассажиропоток')
    plt.plot(df_full_clean['date'], fitted_values, label='Прогноз модели')
    plt.title(f'SARIMAX {order} с учетом тональности новостей, RMSE={rmse:.2f}')
    plt.legend()
    plt.grid()
    plt.show()

    """с обучением"""
    y = df_full_clean['Passengers_thousands'].values

    train_size = int(len(y) * 0.8)
    y_train, y_test = y[:train_size], y[train_size:]
    X_train, X_test = X_scaled.iloc[:train_size], X_scaled.iloc[train_size:]

    date_train, date_test = df_full_clean['date'].iloc[:train_size], df_full_clean['date'].iloc[train_size:]
    order = (2, 1, 2)
    seasonal_order = (1, 1, 1, 12)

    # order = (1, 1, 3)
    # seasonal_order = (2, 2, 1, 12)
    # Финальная ARIMAX модель с твоими параметрами (2,1,2) и сезонностью (1,1,1,12)
    model = SARIMAX(y_train, order=order, seasonal_order=seasonal_order)
    model_x = SARIMAX(y_train, order=order, seasonal_order=seasonal_order, exog=X_train)
    results = model.fit(disp=False)
    results_x = model_x.fit(disp=False)
    # print(results.aic)

    # Прогноз на test
    forecast = results.forecast(steps=len(y_test))
    forecast_x = results_x.forecast(steps=len(y_test), exog=X_test)
    # Метрики
    mae = mean_absolute_error(y_test, forecast)
    mae_x = mean_absolute_error(y_test, forecast_x)
    rmse = np.sqrt(mean_squared_error(y_test, forecast))
    rmse_x = np.sqrt(mean_squared_error(y_test, forecast_x))

    print(f'MAE: {mae:.2f}, RMSE: {rmse:.2f}')
    print(f'MAE X: {mae_x:.2f}, RMSE X: {rmse_x:.2f}')
    # print(results.summary())

    # Построим итоговый график
    plt.figure(figsize=(12, 6))
    plt.plot(df_full_clean['date'], y, label='Фактический пассажиропоток')
    plt.plot(date_test, forecast, label=f'Прогноз SARIMA {order} ')
    plt.axvline(date_test.iloc[0], color='k', linestyle='--', label='Train/Test разделение')
    plt.title(f'SARIMA {order} прогноз, MAE: {mae:.2f}, RMSE: {rmse:.2f}')
    plt.xlabel('Дата')
    plt.ylabel('Пассажиропоток (тыс. чел.)')
    plt.legend()
    plt.grid()
    plt.show()

    # Построим итоговый график
    plt.figure(figsize=(12, 6))
    plt.plot(df_full_clean['date'], y, label='Фактический пассажиропоток')
    plt.plot(date_test, forecast_x, label=f'Прогноз SARIMAX {order} ')
    plt.axvline(date_test.iloc[0], color='k', linestyle='--', label='Train/Test разделение')
    plt.title(f'SARIMAX {order} прогноз, MAE: {mae_x:.2f}, RMSE: {rmse_x:.2f}')
    plt.xlabel('Дата')
    plt.ylabel('Пассажиропоток (тыс. чел.)')
    plt.legend()
    plt.grid()
    plt.show()


# arimax()


def arimax_test():
    sentiment_cols_lag1 = [
        # 'lenta_title_sentiment_lag1',
        # 'ato_text_sentiment_lag1',
        # 'a21_text_sentiment_lag1', 'a21_title_sentiment_lag1',
    ]

    sentiment_cols_lag2 = [
        'lenta_title_sentiment_lag2',
        'ato_text_sentiment_lag2',
        # 'a21_text_sentiment_lag2', 'a21_title_sentiment_lag2',
    ]

    sentiment_cols_lag3 = [
        'lenta_title_sentiment_lag3',
        'ato_text_sentiment_lag3',
        'a21_text_sentiment_lag3', 'a21_title_sentiment_lag3',
    ]

    residual_cols = [
        'Passengers_thousands',
        'Passengers_thousands_diff',
        'Passengers_thousands_resid',
        'Passengers_Domestic',
        'Passengers_International'
    ]

    # Удаляем строки с пропусками
    all_cols = residual_cols + sentiment_cols_lag1 + sentiment_cols_lag2 + sentiment_cols_lag3
    df_full_clean = df_merged.dropna(subset=all_cols).copy()

    # Формируем экзогенные переменные (тональности)
    # exog_vars = ['lenta_text_sentiment_diff_lag1', 'lenta_title_sentiment_lag1']
    # exog_vars = ['ato_text_sentiment', 'ato_title_sentiment']

    exog_vars = df_full_clean[sentiment_cols_lag2]

    y = df_full_clean['Passengers_thousands_diff']

    # Train-test разбиение (80% train)
    train_size = int(len(y) * 0.8)
    y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]
    X_train, X_test = exog_vars.iloc[:train_size], exog_vars.iloc[train_size:]
    date_train, date_test = df_full_clean['date'].iloc[:train_size], df_full_clean['date'].iloc[train_size:]

    # Перебираем p, d, q
    p = d = q = range(0, 3)
    pdq = list(itertools.product(p, d, q))

    best_aic = float("inf")
    best_order = None

    res = []

    # pdq = [(0, 0, 1), (0, 0, 2), (0, 2, 2),
    #        (1, 0, 0),(1, 0, 2), (1, 2, 0), (1, 2, 1),(1, 2, 2),
    #        (2, 0, 0),(2, 0, 1), (2, 2, 1),(2, 2, 2)
    #        ]

    # Перебор по всем параметрам
    for order in pdq:
        try:
            # Модель без экзогенных переменных (обычный ARIMA)
            model_no_exog = SARIMAX(y_train, order=order, seasonal_order=(1, 1, 1, 12))
            results_no_exog = model_no_exog.fit(disp=False)
            forecast_no_exog = results_no_exog.forecast(steps=len(y_test))

            mae_no_exog = mean_absolute_error(y_test, forecast_no_exog)
            rmse_no_exog = np.sqrt(mean_squared_error(y_test, forecast_no_exog))

            # Модель с экзогенными переменными
            model_exog = SARIMAX(y_train, exog=X_train, order=order, seasonal_order=(1, 1, 1, 12))
            results_exog = model_exog.fit(disp=False)
            forecast_exog = results_exog.forecast(steps=len(y_test), exog=X_test)

            mae_exog = mean_absolute_error(y_test, forecast_exog)
            rmse_exog = np.sqrt(mean_squared_error(y_test, forecast_exog))

            res.append({
                'order': order,
                'target': 'Passengers_thousands_resid',
                'sentiment': sentiment_cols_lag2,
                'лаг': 1,
                'mae_exog': mae_exog,
                'rmse_exog': rmse_exog,
                'mae_no_exog': mae_no_exog,
                'rmse_no_exog': rmse_no_exog

            })

            # Построение графиков
            plt.figure(figsize=(12, 5))

            plt.subplot(1, 2, 1)
            plt.plot(df_full_clean['date'], y, label="Факт Passengers_thousands_diff", color="black")
            plt.plot(date_test, forecast_exog, label="Прогноз ARIMAX", color="green")
            plt.axvline(date_test.iloc[0], color='k', linestyle='--', label='Train/Test разделение')
            plt.title(f"ARIMAX {order}  with exog lag2 \nMAE={mae_exog:.2f}, RMSE={rmse_exog:.2f}")
            plt.legend()

            plt.subplot(1, 2, 2)
            plt.plot(df_full_clean['date'], y, label="Факт Passengers_thousands_diff", color="black")
            plt.plot(date_test, forecast_no_exog, label="Прогноз ARIMA", color="blue")
            plt.axvline(date_test.iloc[0], color='k', linestyle='--', label='Train/Test разделение')
            plt.title(f"ARIMA {order} \nMAE={mae_no_exog:.2f}, RMSE={rmse_no_exog:.2f}")
            plt.legend()

            plt.tight_layout()
            plt.show()

        except Exception as e:
            print(f"Ошибка на параметрах {order}: {e}")

    # res_df = pd.DataFrame(res).sort_values('rmse_exog')
    # res_df.to_csv('arima_test.csv', index=False)


# arimax_test()


def var():
    # Все пары тональностей которые будем проверять
    sentiment_vars = [
        # 'lenta_text_sentiment', 'lenta_text_sentiment_diff',
        'lenta_title_sentiment',
        # 'ato_text_sentiment', 'ato_title_sentiment',
        # 'a21_text_sentiment', 'a21_title_sentiment'
    ]

    pass_cols = [
        'Passengers_thousands_resid',
        # 'Passengers_Domestic_resid',
        # 'Passengers_International_resid',
        # 'Passengers_Domestic_diff',
        # 'Passengers_International_diff',
        'Passengers_thousands_diff',

    ]

    # Сохраняем итоговые результаты в список
    all_results = []

    lag_sent = 0

    # Перебираем все пары
    for pass_col in pass_cols:
        for sentiment_col in sentiment_vars:
            df_var = df_merged[['date', pass_col, sentiment_col]].copy()

            # Сдвигаем тональность на 1 месяц
            sentiment_col_name = f'{sentiment_col}_lag{lag_sent}'
            df_var[sentiment_col_name] = df_var[sentiment_col].shift(lag_sent)

            df_var.dropna(inplace=True)

            # Подготавливаем данные для VAR
            data_for_var = df_var[[pass_col, sentiment_col_name]]

            # Проверяем стационарность (на всякий случай)
            adf_passengers = adfuller(data_for_var[pass_col])[1]
            adf_sentiment = adfuller(data_for_var[sentiment_col_name])[1]

            # Подбор оптимального лага VAR (до 6 месяцев)
            model = VAR(data_for_var)
            lag_results = model.select_order(maxlags=6)
            lag = lag_results.aic

            # Берем оптимальный лаг (например, пусть VAR(2))
            var_model = model.fit(lag)
            # print(var_model.summary())

            lag_order = var_model.k_ar
            forecast = var_model.forecast(data_for_var.values[-lag_order:], 5)
            print(forecast)

            res_obj = {'Target': pass_col,
                       'Sentiment': sentiment_col_name,
                       'ADF_passengers_p': adf_passengers,
                       'ADF_sentiment_p': adf_sentiment,
                       'AIC': var_model.aic
                       }

            for i in range(1, lag + 1):
                res_obj[f'L{i}_Coefficient'] = var_model.params.loc[f'L{i}.' + sentiment_col_name, pass_col]
                res_obj[f'L{i}_p-value'] = var_model.pvalues.loc[f'L{i}.' + sentiment_col_name, pass_col]

            print(res_obj)
            all_results.append(res_obj)

    # Собираем в итоговую таблицу
    # results_df = pd.DataFrame(all_results)
    # results_df.to_csv(f'var_results_lag{lag_sent}.csv', index=False)

    # results_df = pd.read_csv('var_results.csv')

    # # Добавляем флаг значимости (p < 0.05) для каждого лага
    # results_df['L1_Significant'] = results_df['L1_p-value'] < 0.05
    # results_df['L2_Significant'] = results_df['L2_p-value'] < 0.05
    #
    # # # Оставим в таблице самое основное для диплома
    # # df_summary = results_df[[
    # #     'Target', 'Sentiment',
    # #     'L1_Coefficient', 'L1_p-value', 'L1_Significant',
    # #     'L2_Coefficient', 'L2_p-value', 'L2_Significant'
    # # ]]
    #
    # # Сохраним чистую таблицу для вставки в диплом
    # results_df.to_csv(f'var_results_lag{lag}_summary.csv', index=False)


# var()


def var_irf():
    irf_pairs = [

    ]

    sentiment_vars = [
        'lenta_text_sentiment', 'lenta_text_sentiment_diff', 'lenta_title_sentiment',
        # 'ato_text_sentiment', 'ato_title_sentiment',
        # 'a21_text_sentiment', 'a21_title_sentiment',

        'lenta_text_sentiment_lag1', 'lenta_text_sentiment_diff_lag1', 'lenta_title_sentiment_lag1',
        # 'ato_text_sentiment_lag1', 'ato_title_sentiment_lag1',
        # 'a21_text_sentiment_lag1', 'a21_title_sentiment_lag1',

        # 'lenta_text_sentiment_lag2', 'lenta_text_sentiment_diff_lag2', 'lenta_title_sentiment_lag2',
        # 'ato_text_sentiment_lag2', 'ato_title_sentiment_lag2',
        # 'a21_text_sentiment_lag2', 'a21_title_sentiment_lag2'
    ]

    pass_cols = [
        'Passengers_thousands_resid',
        # 'Passengers_Domestic_resid',
        # 'Passengers_International_resid',
        # 'Passengers_Domestic_diff',
        # 'Passengers_International_diff',
        'Passengers_thousands_diff',

    ]

    for pass_col in pass_cols:
        for sentiment_col in sentiment_vars:
            irf_pairs.append((pass_col, sentiment_col))

    # irf_pairs = [('Passengers_thousands_diff', 'lenta_title_sentiment_lag1')]
    # irf_pairs = [('Passengers_thousands_resid', 'lenta_title_sentiment_lag1')]

    # Строим IRF для каждой пары (со сдвигом лаг 1 месяц)
    for target_col, sentiment_col in irf_pairs:
        df_pair = df_merged[['date', target_col, sentiment_col]].copy()
        df_pair.dropna(inplace=True)

        data_for_var = df_pair[[target_col, sentiment_col]]

        model = VAR(data_for_var)
        lag_results = model.select_order(maxlags=6)
        lag = lag_results.aic
        var_model = model.fit(lag)
        var_model.plot_forecast(10)
        # var_model.plot_acorr()

        irf = var_model.irf(12)

        irf.plot(orth=False)
        # plt.suptitle(f'IRF: Общий пассажиропоток (дифф.) - заголовки Lenta.ru (лаг 1 месяц)', fontsize=14)
        plt.suptitle(f'IRF: {target_col} - {sentiment_col}', fontsize=14)
        # plt.grid()
        # plt.legend()
        # plt.savefig(f"{target_col}, {sentiment_col}.png")
        plt.show()

var_irf()

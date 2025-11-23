"""
Лабораторна робота №5: Алгоритми ковзного вікна для обробки Time Series
Автор: Ващишин Ілля Леонідович
Група: ІО-25

Реалізація:
- Група вимог 1: MA, ARMA, ARIMA з екстраполяцією
- Група вимог 2: Оптимізація параметрів, порівняння з МНК
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from datetime import datetime
import requests
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from itertools import product
import json

plt.rcParams['figure.figsize'] = (20, 14)
plt.rcParams['font.size'] = 10


class TimeSeriesMovingAverageAnalyzer:
    """Клас для аналізу часових рядів методами ковзного вікна"""

    def __init__(self):
        self.data = None
        self.data_source = None
        self.column_name = None

    #Отримання даних

    def get_data_source(self):
        """Вибір джерела даних"""
        print("\nВИБІР ДЖЕРЕЛА ДАНИХ")
        print("1 - Парсинг реальних даних з API НБУ")
        print("2 - Синтез штучних даних")

        while True:
            choice = input("\nВаш вибір (1 або 2): ").strip()
            if choice in ['1', '2']:
                return choice
            print("Помилка! Введіть 1 або 2")

    def parse_currency_data(self):
        """Парсинг даних з API НБУ"""
        print("\nПАРСИНГ ДАНИХ З API НБУ")

        currencies = {
            '1': ('USD', 840),
            '2': ('EUR', 978),
            '3': ('PLN', 985)
        }

        print("\nОберіть валюту:")
        for key, (name, code) in currencies.items():
            print(f"{key} - {name}")

        while True:
            choice = input("\nВаш вибір (1-3): ").strip()
            if choice in currencies:
                currency_name, _ = currencies[choice]
                break
            print("Помилка! Введіть 1, 2 або 3")

        end_date = datetime.now()
        start_date = end_date - pd.Timedelta(days=365)

        print(f"\nЗавантаження {currency_name}...")
        print(f"Період: {start_date.strftime('%Y-%m-%d')} - {end_date.strftime('%Y-%m-%d')}")

        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        rates = []
        valid_dates = []

        for i, date in enumerate(dates):
            if i % 50 == 0:
                print(f"  Прогрес: {i}/{len(dates)} днів")

            date_str = date.strftime('%Y%m%d')
            url = f'https://bank.gov.ua/NBUStatService/v1/statdirectory/exchange?valcode={currency_name}&date={date_str}&json'

            try:
                response = requests.get(url, timeout=5)
                if response.status_code == 200:
                    data = response.json()
                    if data and len(data) > 0:
                        rates.append(data[0]['rate'])
                        valid_dates.append(date)
            except:
                continue

            if i % 10 == 0:
                import time
                time.sleep(0.1)

        if len(rates) == 0:
            print("\nНе вдалося отримати дані!")
            return None

        self.data = np.array(rates)
        self.data_source = f'parsed_{currency_name}'
        self.column_name = currency_name

        df = pd.DataFrame({'date': valid_dates, 'value': rates})
        filename = f'lab5_parsed_{currency_name}_data.csv'
        df.to_csv(filename, index=False, encoding='utf-8')

        print(f"\nПарсинг завершено!")
        print(f"Отримано {len(rates)} записів")
        print(f"Збережено: {filename}")

        return self.data

    def synthesize_data(self):
        """Синтез штучних даних"""
        print("\nСИНТЕЗ ШТУЧНИХ ДАНИХ")

        print("\nОберіть тип тренду:")
        print("1 - Квадратичний")
        print("2 - Лінійний")
        print("3 - Кубічний")

        while True:
            trend_choice = input("\nТип тренду (1-3): ").strip()
            if trend_choice in ['1', '2', '3']:
                break
            print("Помилка! Введіть 1, 2 або 3")

        print("\nОберіть тип похибки:")
        print("1 - Нормальна")
        print("2 - Експоненційна")

        while True:
            noise_choice = input("\nТип похибки (1-2): ").strip()
            if noise_choice in ['1', '2']:
                break
            print("Помилка! Введіть 1 або 2")

        n = 500
        x = np.linspace(0, 10, n)

        if trend_choice == '1':
            trend = 1.5 * x**2 + 2 * x + 40
            trend_name = "квадратичний"
        elif trend_choice == '2':
            trend = 4 * x + 35
            trend_name = "лінійний"
        else:
            trend = 0.3 * x**3 + 0.5 * x**2 + 2 * x + 30
            trend_name = "кубічний"

        if noise_choice == '1':
            noise = np.random.normal(0, 2, n)
            noise_name = "нормальна"
        else:
            noise = np.random.exponential(1.5, n) - 1.5
            noise_name = "експоненційна"

        self.data = trend + noise
        self.data_source = f'synthetic_{trend_name}_{noise_name}'
        self.column_name = f'{trend_name}+{noise_name}'

        print(f"\nСинтез завершено!")
        print(f"Тренд: {trend_name}")
        print(f"Похибка: {noise_name}")
        print(f"Розмір: {n} точок")

        return self.data

    #Дослідження властивостей

    def analyze_properties(self, data):
        """Дослідження властивостей часового ряду"""
        print("\nДОСЛІДЖЕННЯ ВЛАСТИВОСТЕЙ ДАНИХ")

        properties = {}

        # Базові статистики
        properties['mean'] = np.mean(data)
        properties['std'] = np.std(data)
        properties['min'] = np.min(data)
        properties['max'] = np.max(data)
        properties['size'] = len(data)

        print(f"\nБАЗОВІ СТАТИСТИКИ:")
        print(f"  Середнє: {properties['mean']:.4f}")
        print(f"  СКВ: {properties['std']:.4f}")
        print(f"  Мін/Макс: {properties['min']:.4f} / {properties['max']:.4f}")
        print(f"  Розмір: {properties['size']}")

        # Тест Дікі-Фуллера на стаціонарність
        try:
            adf_result = adfuller(data)
            properties['adf_statistic'] = adf_result[0]
            properties['adf_pvalue'] = adf_result[1]
            properties['is_stationary'] = adf_result[1] < 0.05

            print(f"\nТЕСТ СТАЦІОНАРНОСТІ (ADF):")
            print(f"  Статистика: {adf_result[0]:.4f}")
            print(f"  P-value: {adf_result[1]:.4f}")
            print(f"  Стаціонарний: {'ТАК' if adf_result[1] < 0.05 else 'НІ'}")

            if adf_result[1] >= 0.05:
                print(f"  ️  Потрібне диференціювання для ARIMA")
        except:
            properties['is_stationary'] = None
            print(f"\n️  Тест стаціонарності не вдалося виконати")

        # Автокореляція
        try:
            acf_values = acf(data, nlags=40)
            pacf_values = pacf(data, nlags=40)
            properties['acf'] = acf_values
            properties['pacf'] = pacf_values

            print(f"\nАВТОКОРЕЛЯЦІЯ:")
            print(f"  ACF(1): {acf_values[1]:.4f}")
            print(f"  ACF(5): {acf_values[5]:.4f}")
            print(f"  PACF(1): {pacf_values[1]:.4f}")
        except:
            properties['acf'] = None
            properties['pacf'] = None

        return properties

    #Методи ковзного вікна

    def simple_moving_average(self, data, window):
        """Простий Moving Average"""
        ma = np.convolve(data, np.ones(window)/window, mode='valid')
        # Доповнюємо до повної довжини
        padding = np.full(window-1, ma[0])
        ma_full = np.concatenate([padding, ma])
        return ma_full

    def weighted_moving_average(self, data, window):
        """Зважений Moving Average"""
        weights = np.arange(1, window + 1)
        weights = weights / weights.sum()
        wma = np.convolve(data, weights[::-1], mode='valid')
        padding = np.full(window-1, wma[0])
        wma_full = np.concatenate([padding, wma])
        return wma_full

    def exponential_moving_average(self, data, alpha=0.3):
        """Експоненційний Moving Average"""
        ema = np.zeros_like(data)
        ema[0] = data[0]
        for i in range(1, len(data)):
            ema[i] = alpha * data[i] + (1 - alpha) * ema[i-1]
        return ema

    #ARIMA моделі

    def fit_arima_model(self, data, order):
        """Підгонка ARIMA моделі"""
        try:
            model = ARIMA(data, order=order)
            fitted_model = model.fit()
            return fitted_model
        except Exception as e:
            print(f"  ️  Помилка ARIMA{order}: {str(e)[:50]}")
            return None

    def find_best_arima(self, data, max_p=5, max_d=2, max_q=5):
        """Пошук оптимальних параметрів ARIMA"""
        print("\nПОШУК ОПТИМАЛЬНИХ ПАРАМЕТРІВ ARIMA...")

        best_aic = np.inf
        best_order = None
        best_model = None

        tested = 0
        total = (max_p + 1) * (max_d + 1) * (max_q + 1)

        for p, d, q in product(range(max_p + 1), range(max_d + 1), range(max_q + 1)):
            if p == 0 and d == 0 and q == 0:
                continue

            tested += 1
            if tested % 10 == 0:
                print(f"  Протестовано: {tested}/{total}")

            try:
                model = ARIMA(data, order=(p, d, q))
                fitted = model.fit()

                if fitted.aic < best_aic:
                    best_aic = fitted.aic
                    best_order = (p, d, q)
                    best_model = fitted
            except:
                continue

        print(f"\nОПТИМАЛЬНА МОДЕЛЬ:")
        print(f"  Порядок: ARIMA{best_order}")
        print(f"  AIC: {best_aic:.2f}")

        return best_model, best_order, best_aic

    def extrapolate_arima(self, model, steps):
        """Екстраполяція за допомогою ARIMA"""
        forecast = model.forecast(steps=steps)
        return forecast

    #Метрики якості

    def calculate_metrics(self, actual, predicted):
        """Розрахунок метрик якості"""
        # Вирівнюємо довжини
        min_len = min(len(actual), len(predicted))
        actual = actual[:min_len]
        predicted = predicted[:min_len]

        mse = np.mean((actual - predicted)**2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(actual - predicted))

        ss_res = np.sum((actual - predicted)**2)
        ss_tot = np.sum((actual - np.mean(actual))**2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

        mape = np.mean(np.abs((actual - predicted) / (actual + 1e-10))) * 100

        return {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'MAPE': mape
        }

    #МНК для порівняння

    def fit_polynomial_lsm(self, data, degree=2):
        """МНК поліноміальна регресія"""
        x = np.arange(len(data))
        coeffs = np.polyfit(x, data, degree)
        poly_model = np.poly1d(coeffs)
        fitted = poly_model(x)
        return fitted, poly_model

    #Головний аналіз

    def run_full_analysis(self):
        """Повний цикл аналізу"""
        print("ЛАБОРАТОРНА РОБОТА №5")
        print("Алгоритми ковзного вікна для обробки Time Series")

        # 1. Отримання даних
        source = self.get_data_source()

        if source == '1':
            data = self.parse_currency_data()
        else:
            data = self.synthesize_data()

        if data is None:
            print("\nПомилка отримання даних!")
            return

        # 2. Дослідження властивостей
        properties = self.analyze_properties(data)

        #Група вимог 1

        print("\nГРУПА ВИМОГ 1: ОСНОВНИЙ АНАЛІЗ")

        # 3. Moving Average з різними вікнами
        print("\nMOVING AVERAGE (MA):")

        ma_results = {}
        windows = [5, 10, 20, 30]

        for window in windows:
            ma = self.simple_moving_average(data, window)
            metrics = self.calculate_metrics(data, ma)
            ma_results[window] = {'fitted': ma, 'metrics': metrics}
            print(f"\n  MA(window={window}):")
            print(f"    RMSE: {metrics['RMSE']:.4f}")
            print(f"    R²: {metrics['R2']:.4f}")

        # Вибір найкращого вікна
        best_window = min(ma_results.keys(),
                         key=lambda w: ma_results[w]['metrics']['RMSE'])
        print(f"\n  Найкраще вікно: {best_window}")

        # 4. Weighted MA
        print("\nWEIGHTED MOVING AVERAGE (WMA):")
        wma = self.weighted_moving_average(data, best_window)
        wma_metrics = self.calculate_metrics(data, wma)
        print(f"  RMSE: {wma_metrics['RMSE']:.4f}")
        print(f"  R²: {wma_metrics['R2']:.4f}")

        # 5. Exponential MA
        print("\nEXPONENTIAL MOVING AVERAGE (EMA):")
        alphas = [0.1, 0.3, 0.5, 0.7]
        ema_results = {}

        for alpha in alphas:
            ema = self.exponential_moving_average(data, alpha)
            metrics = self.calculate_metrics(data, ema)
            ema_results[alpha] = {'fitted': ema, 'metrics': metrics}
            print(f"\n  EMA(α={alpha}):")
            print(f"    RMSE: {metrics['RMSE']:.4f}")
            print(f"    R²: {metrics['R2']:.4f}")

        best_alpha = min(ema_results.keys(),
                        key=lambda a: ema_results[a]['metrics']['RMSE'])
        print(f"\n   Найкраща α: {best_alpha}")

        # 6. ARIMA модель
        print("\n ARIMA МОДЕЛЬ:")
        arima_model, arima_order, arima_aic = self.find_best_arima(data)

        if arima_model:
            arima_fitted = arima_model.fittedvalues
            arima_metrics = self.calculate_metrics(data, arima_fitted)
            print(f"\n  Метрики на навчальних даних:")
            print(f"    RMSE: {arima_metrics['RMSE']:.4f}")
            print(f"    R²: {arima_metrics['R2']:.4f}")
            print(f"    MAE: {arima_metrics['MAE']:.4f}")

        # 7. Екстраполяція
        print("\nЕКСТРАПОЛЯЦІЯ:")

        extrapolation_results = {}
        ratios = [0.5, 1.0, 1.5, 2.0]

        for ratio in ratios:
            steps = int(len(data) * ratio)
            print(f"\n   Прогноз на {ratio} інтервалу ({steps} точок):")

            # ARIMA екстраполяція
            if arima_model:
                arima_forecast = self.extrapolate_arima(arima_model, steps)
                extrapolation_results[ratio] = {
                    'arima': arima_forecast
                }
                print(f"    ARIMA: середнє={np.mean(arima_forecast):.4f}, "
                      f"мін/макс={np.min(arima_forecast):.4f}/{np.max(arima_forecast):.4f}")

        #Група вимог 2

        print("\nГРУПА ВИМОГ 2: ОПТИМІЗАЦІЯ ТА ПОРІВНЯННЯ")

        # 8. Оптимізація MA
        print("\nОПТИМІЗАЦІЯ MOVING AVERAGE:")
        print("  Тестування діапазону вікон від 3 до 50...")

        ma_optimization = {}
        for w in range(3, 51):
            ma = self.simple_moving_average(data, w)
            metrics = self.calculate_metrics(data, ma)
            ma_optimization[w] = metrics['RMSE']

        optimal_window = min(ma_optimization.keys(),
                            key=lambda w: ma_optimization[w])
        print(f"\n   Оптимальне вікно: {optimal_window}")
        print(f"     RMSE: {ma_optimization[optimal_window]:.4f}")

        # 9. Оптимізація EMA
        print("\n ОПТИМІЗАЦІЯ EMA:")
        print("  Тестування α від 0.01 до 0.99...")

        ema_optimization = {}
        alphas_test = np.linspace(0.01, 0.99, 50)

        for alpha in alphas_test:
            ema = self.exponential_moving_average(data, alpha)
            metrics = self.calculate_metrics(data, ema)
            ema_optimization[alpha] = metrics['RMSE']

        optimal_alpha = min(ema_optimization.keys(),
                           key=lambda a: ema_optimization[a])
        print(f"\n   Оптимальна α: {optimal_alpha:.3f}")
        print(f"     RMSE: {ema_optimization[optimal_alpha]:.4f}")

        # 10. МНК для порівняння
        print("\n МНК (для порівняння):")
        lsm_degrees = [1, 2, 3, 4, 5]
        lsm_results = {}

        for degree in lsm_degrees:
            fitted, _ = self.fit_polynomial_lsm(data, degree)
            metrics = self.calculate_metrics(data, fitted)
            lsm_results[degree] = {'fitted': fitted, 'metrics': metrics}
            print(f"\n  Поліном {degree}-го порядку:")
            print(f"    RMSE: {metrics['RMSE']:.4f}")
            print(f"    R²: {metrics['R2']:.4f}")

        best_degree = min(lsm_results.keys(),
                         key=lambda d: lsm_results[d]['metrics']['RMSE'])
        print(f"\n   Найкращий порядок: {best_degree}")

        # 11. Порівняльна таблиця
        print("\nПОРІВНЯЛЬНА ТАБЛИЦЯ МЕТОДІВ")

        comparison = {
            'MA (оптимізований)': ma_results[best_window]['metrics'],
            'WMA': wma_metrics,
            'EMA (оптимізований)': ema_results[best_alpha]['metrics'],
            'ARIMA': arima_metrics if arima_model else None,
            'МНК (оптимізований)': lsm_results[best_degree]['metrics']
        }

        print(f"\n{'Метод':<25} {'RMSE':<12} {'MAE':<12} {'R²':<12} {'MAPE,%':<12}")
        print("-" * 73)

        for method, metrics in comparison.items():
            if metrics:
                print(f"{method:<25} {metrics['RMSE']:<12.4f} {metrics['MAE']:<12.4f} "
                      f"{metrics['R2']:<12.4f} {metrics['MAPE']:<12.2f}")

        # Визначення переможця
        valid_methods = {k: v for k, v in comparison.items() if v is not None}
        best_method = min(valid_methods.keys(),
                         key=lambda m: valid_methods[m]['RMSE'])

        print(f"\nНАЙКРАЩИЙ МЕТОД: {best_method}")
        print(f"   RMSE: {valid_methods[best_method]['RMSE']:.4f}")

        # 12. Візуалізація
        print("\n ВІЗУАЛІЗАЦІЯ...")
        self.visualize_results(
            data, properties,
            ma_results, wma, ema_results,
            arima_model, arima_fitted if arima_model else None, arima_order,
            extrapolation_results,
            lsm_results,
            ma_optimization, ema_optimization,
            best_window, best_alpha, optimal_window, optimal_alpha,
            comparison, best_method
        )

        print(f"\n Графіки збережено: lab5_analysis_{self.data_source}.png")

    #Візуалізація

    def visualize_results(self, data, properties, ma_results, wma, ema_results,
                         arima_model, arima_fitted, arima_order, extrapolation_results,
                         lsm_results, ma_optimization, ema_optimization,
                         best_window, best_alpha, optimal_window, optimal_alpha,
                         comparison, best_method):
        """Комплексна візуалізація"""

        fig = plt.figure(figsize=(24, 18))
        x = np.arange(len(data))

        # 1. Оригінальні дані
        ax1 = plt.subplot(4, 4, 1)
        ax1.plot(x, data, 'b-', linewidth=1, alpha=0.7, label='Дані')
        ax1.set_title('Оригінальні дані', fontweight='bold', fontsize=11)
        ax1.set_xlabel('Індекс')
        ax1.set_ylabel('Значення')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. MA з різними вікнами
        ax2 = plt.subplot(4, 4, 2)
        ax2.plot(x, data, 'b.', alpha=0.3, markersize=2, label='Дані')
        colors = ['red', 'green', 'orange', 'purple']
        for (window, result), color in zip(ma_results.items(), colors):
            ax2.plot(x, result['fitted'], color=color, linewidth=1.5,
                    label=f'MA({window})', alpha=0.7)
        ax2.set_title('Moving Average (різні вікна)', fontweight='bold', fontsize=11)
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)

        # 3. Порівняння MA, WMA, EMA
        ax3 = plt.subplot(4, 4, 3)
        ax3.plot(x, data, 'k.', alpha=0.3, markersize=2, label='Дані')
        ax3.plot(x, ma_results[best_window]['fitted'], 'r-', linewidth=2,
                label=f'MA({best_window})', alpha=0.7)
        ax3.plot(x, wma, 'g-', linewidth=2, label=f'WMA({best_window})', alpha=0.7)
        ax3.plot(x, ema_results[best_alpha]['fitted'], 'm-', linewidth=2,
                label=f'EMA({best_alpha})', alpha=0.7)
        ax3.set_title('Порівняння MA, WMA, EMA', fontweight='bold', fontsize=11)
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3)

        # 4. ARIMA модель
        ax4 = plt.subplot(4, 4, 4)
        if arima_fitted is not None:
            ax4.plot(x, data, 'b.', alpha=0.4, markersize=3, label='Дані')
            ax4.plot(x[:len(arima_fitted)], arima_fitted, 'r-', linewidth=2,
                    label=f'ARIMA{arima_order}')
            ax4.set_title(f'ARIMA{arima_order}', fontweight='bold', fontsize=11)
            ax4.legend()
        else:
            ax4.text(0.5, 0.5, 'ARIMA\nне доступна', ha='center', va='center',
                    transform=ax4.transAxes, fontsize=14)
        ax4.grid(True, alpha=0.3)

        # 5. ACF
        ax5 = plt.subplot(4, 4, 5)
        if properties['acf'] is not None:
            ax5.stem(properties['acf'][:40], basefmt=' ')
            ax5.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
            ax5.axhline(y=1.96/np.sqrt(len(data)), color='r', linestyle='--', linewidth=1)
            ax5.axhline(y=-1.96/np.sqrt(len(data)), color='r', linestyle='--', linewidth=1)
            ax5.set_title('Автокореляційна функція (ACF)', fontweight='bold', fontsize=11)
            ax5.set_xlabel('Lag')
        else:
            ax5.text(0.5, 0.5, 'ACF\nне доступна', ha='center', va='center',
                    transform=ax5.transAxes)
        ax5.grid(True, alpha=0.3)

        # 6. PACF
        ax6 = plt.subplot(4, 4, 6)
        if properties['pacf'] is not None:
            ax6.stem(properties['pacf'][:40], basefmt=' ')
            ax6.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
            ax6.axhline(y=1.96/np.sqrt(len(data)), color='r', linestyle='--', linewidth=1)
            ax6.axhline(y=-1.96/np.sqrt(len(data)), color='r', linestyle='--', linewidth=1)
            ax6.set_title('Часткова автокореляція (PACF)', fontweight='bold', fontsize=11)
            ax6.set_xlabel('Lag')
        else:
            ax6.text(0.5, 0.5, 'PACF\nне доступна', ha='center', va='center',
                    transform=ax6.transAxes)
        ax6.grid(True, alpha=0.3)

        # 7. Оптимізація MA вікна
        ax7 = plt.subplot(4, 4, 7)
        windows = list(ma_optimization.keys())
        rmse_values = list(ma_optimization.values())
        ax7.plot(windows, rmse_values, 'b-', linewidth=2)
        ax7.axvline(x=optimal_window, color='r', linestyle='--', linewidth=2,
                   label=f'Оптимум: {optimal_window}')
        ax7.set_title('Оптимізація MA (вікно)', fontweight='bold', fontsize=11)
        ax7.set_xlabel('Розмір вікна')
        ax7.set_ylabel('RMSE')
        ax7.legend()
        ax7.grid(True, alpha=0.3)

        # 8. Оптимізація EMA alpha
        ax8 = plt.subplot(4, 4, 8)
        alphas = list(ema_optimization.keys())
        rmse_values = list(ema_optimization.values())
        ax8.plot(alphas, rmse_values, 'g-', linewidth=2)
        ax8.axvline(x=optimal_alpha, color='r', linestyle='--', linewidth=2,
                   label=f'Оптимум: {optimal_alpha:.3f}')
        ax8.set_title('Оптимізація EMA (alpha)', fontweight='bold', fontsize=11)
        ax8.set_xlabel('Alpha')
        ax8.set_ylabel('RMSE')
        ax8.legend()
        ax8.grid(True, alpha=0.3)

        # 9. Екстраполяція 0.5
        ax9 = plt.subplot(4, 4, 9)
        if 0.5 in extrapolation_results:
            forecast_05 = extrapolation_results[0.5]['arima']
            x_forecast = np.arange(len(data), len(data) + len(forecast_05))
            ax9.plot(x, data, 'b-', linewidth=1.5, label='Історичні')
            ax9.plot(x_forecast, forecast_05, 'r--', linewidth=2, label='Прогноз 0.5x')
            ax9.axvline(x=len(data), color='orange', linestyle=':', linewidth=2)
            ax9.set_title('Екстраполяція: 0.5 інтервалу', fontweight='bold', fontsize=11)
            ax9.legend()
        ax9.grid(True, alpha=0.3)

        # 10. Екстраполяція 1.0
        ax10 = plt.subplot(4, 4, 10)
        if 1.0 in extrapolation_results:
            forecast_10 = extrapolation_results[1.0]['arima']
            x_forecast = np.arange(len(data), len(data) + len(forecast_10))
            ax10.plot(x, data, 'b-', linewidth=1.5, label='Історичні')
            ax10.plot(x_forecast, forecast_10, 'r--', linewidth=2, label='Прогноз 1.0x')
            ax10.axvline(x=len(data), color='orange', linestyle=':', linewidth=2)
            ax10.set_title('Екстраполяція: 1.0 інтервалу', fontweight='bold', fontsize=11)
            ax10.legend()
        ax10.grid(True, alpha=0.3)

        # 11. Екстраполяція 1.5
        ax11 = plt.subplot(4, 4, 11)
        if 1.5 in extrapolation_results:
            forecast_15 = extrapolation_results[1.5]['arima']
            x_forecast = np.arange(len(data), len(data) + len(forecast_15))
            ax11.plot(x, data, 'b-', linewidth=1.5, label='Історичні')
            ax11.plot(x_forecast, forecast_15, 'r--', linewidth=2, label='Прогноз 1.5x')
            ax11.axvline(x=len(data), color='orange', linestyle=':', linewidth=2)
            ax11.set_title('Екстраполяція: 1.5 інтервалу', fontweight='bold', fontsize=11)
            ax11.legend()
        ax11.grid(True, alpha=0.3)

        # 12. Екстраполяція 2.0
        ax12 = plt.subplot(4, 4, 12)
        if 2.0 in extrapolation_results:
            forecast_20 = extrapolation_results[2.0]['arima']
            x_forecast = np.arange(len(data), len(data) + len(forecast_20))
            ax12.plot(x, data, 'b-', linewidth=1.5, label='Історичні')
            ax12.plot(x_forecast, forecast_20, 'r--', linewidth=2, label='Прогноз 2.0x')
            ax12.axvline(x=len(data), color='orange', linestyle=':', linewidth=2)
            ax12.set_title('Екстраполяція: 2.0 інтервалу', fontweight='bold', fontsize=11)
            ax12.legend()
        ax12.grid(True, alpha=0.3)

        # 13. МНК поліноми
        ax13 = plt.subplot(4, 4, 13)
        ax13.plot(x, data, 'b.', alpha=0.3, markersize=2, label='Дані')
        colors = ['red', 'green', 'orange', 'purple', 'brown']
        for (degree, result), color in zip(lsm_results.items(), colors):
            ax13.plot(x, result['fitted'], color=color, linewidth=1.5,
                     label=f'Deg {degree}', alpha=0.7)
        ax13.set_title('МНК (різні порядки)', fontweight='bold', fontsize=11)
        ax13.legend(fontsize=8)
        ax13.grid(True, alpha=0.3)

        # 14. Порівняльна діаграма RMSE
        ax14 = plt.subplot(4, 4, 14)
        methods = []
        rmse_vals = []
        colors_bar = []

        for method, metrics in comparison.items():
            if metrics:
                methods.append(method.replace(' (оптимізований)', ''))
                rmse_vals.append(metrics['RMSE'])
                colors_bar.append('green' if method == best_method else 'lightblue')

        ax14.barh(methods, rmse_vals, color=colors_bar, edgecolor='black')
        ax14.set_xlabel('RMSE')
        ax14.set_title('Порівняння методів (RMSE)', fontweight='bold', fontsize=11)
        ax14.grid(True, alpha=0.3, axis='x')

        # 15. Порівняльна діаграма R²
        ax15 = plt.subplot(4, 4, 15)
        r2_vals = []

        for method in methods:
            for full_method, metrics in comparison.items():
                if metrics and method in full_method:
                    r2_vals.append(metrics['R2'])
                    break

        ax15.barh(methods, r2_vals, color=colors_bar, edgecolor='black')
        ax15.set_xlabel('R²')
        ax15.set_title('Порівняння методів (R²)', fontweight='bold', fontsize=11)
        ax15.grid(True, alpha=0.3, axis='x')

        # 16. Підсумкова інформація
        ax16 = plt.subplot(4, 4, 16)
        ax16.axis('off')

        summary_text = f"""
ПІДСУМКОВІ РЕЗУЛЬТАТИ

Джерело: {self.data_source}
Розмір: {len(data)} точок

ВЛАСТИВОСТІ:
• Середнє: {properties['mean']:.2f}
• СКВ: {properties['std']:.2f}
• Стаціонарний: {'✓' if properties['is_stationary'] else '✗'}

ОПТИМАЛЬНІ ПАРАМЕТРИ:
• MA вікно: {optimal_window}
• EMA alpha: {optimal_alpha:.3f}
• ARIMA: {arima_order if arima_model else 'N/A'}

НАЙКРАЩИЙ МЕТОД:
 {best_method}
   RMSE: {comparison[best_method]['RMSE']:.4f}
   R²: {comparison[best_method]['R2']:.4f}
"""

        ax16.text(0.1, 0.5, summary_text, fontsize=10, verticalalignment='center',
                 fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()
        filename = f'lab5_analysis_{self.data_source}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()


def main():
    """Головна функція"""
    analyzer = TimeSeriesMovingAverageAnalyzer()
    analyzer.run_full_analysis()


if __name__ == "__main__":
    main()
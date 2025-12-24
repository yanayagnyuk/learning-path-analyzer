"""
Модуль для визуализации результатов анализа
"""

import matplotlib.pyplot as plt
import os
import logging

logger = logging.getLogger(__name__)

class ResultsVisualizer:
    """Визуализатор результатов анализа"""
    
    def __init__(self, analysis_results):
        """
        Инициализация визуализатора
        
        Args:
            analysis_results: результаты анализа из LearningPathAnalyzer
        """
        self.results = analysis_results
        self.output_dir = "reports"
        
        # Создаем директорию для отчетов
        os.makedirs(self.output_dir, exist_ok=True)
    
    def create_dashboard(self):
        """
        Создание дашборда с визуализациями
        
        Returns:
            Словарь с путями к созданным файлам
        """
        logger.info("Создание визуального дашборда...")
        
        created_files = {}
        
        try:
            # 1. Распределение активностей
            created_files['activity_distribution'] = self.plot_activity_distribution()
            
            # 2. Временные паттерны
            created_files['time_patterns'] = self.plot_time_patterns()
            
            # 3. Корреляции
            created_files['correlations'] = self.plot_correlations()
            
            # 4. Профили студентов
            created_files['student_profiles'] = self.plot_student_profiles()
            
            logger.info(f"Дашборд создан. Файлы: {list(created_files.keys())}")
            
        except Exception as e:
            logger.error(f"Ошибка при создании дашборда: {e}")
        
        return created_files
    
    def plot_activity_distribution(self):
        """Визуализация распределения активностей"""
        try:
            student_profiles = self.results.get('student_profiles', {})
            
            if not student_profiles:
                return ""
            
            # Собираем данные о распределении активностей
            activity_data = {}
            for student_id, profile in student_profiles.items():
                if 'event_distribution' in profile:
                    for activity, count in profile['event_distribution'].items():
                        activity_data[activity] = activity_data.get(activity, 0) + count
            
            if not activity_data:
                return ""
            
            # Создаем график
            fig, axes = plt.subplots(1, 2, figsize=(15, 6))
            
            # 1. Общее распределение активностей
            activities = list(activity_data.keys())
            counts = list(activity_data.values())
            
            axes[0].bar(activities, counts)
            axes[0].set_title('Общее распределение активностей', fontsize=14, fontweight='bold')
            axes[0].set_xlabel('Тип активности')
            axes[0].set_ylabel('Количество')
            axes[0].tick_params(axis='x', rotation=45)
            
            # 2. Топ студентов по активности
            student_totals = []
            for student_id, profile in student_profiles.items():
                if 'basic_metrics' in profile and 'total_events' in profile['basic_metrics']:
                    student_totals.append((student_id, profile['basic_metrics']['total_events']))
            
            student_totals.sort(key=lambda x: x[1], reverse=True)
            top_students = student_totals[:10]
            
            if top_students:
                student_ids = [s[0] for s in top_students]
                student_counts = [s[1] for s in top_students]
                
                axes[1].bar(student_ids, student_counts)
                axes[1].set_title('Топ-10 студентов по активности', fontsize=14, fontweight='bold')
                axes[1].set_xlabel('ID студента')
                axes[1].set_ylabel('Общее количество активностей')
                axes[1].tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            
            # Сохраняем график
            filepath = os.path.join(self.output_dir, 'activity_distribution.png')
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close()
            
            return filepath
            
        except Exception as e:
            logger.error(f"Ошибка при создании графика распределения активностей: {e}")
            return ""
    
    def plot_time_patterns(self):
        """Визуализация временных паттернов"""
        try:
            time_patterns = self.results.get('time_patterns', {})
            
            if not time_patterns:
                return ""
            
            fig, axes = plt.subplots(1, 2, figsize=(15, 6))
            
            # 1. Распределение по часам
            if 'hourly_distribution' in time_patterns:
                hourly_data = time_patterns['hourly_distribution']
                
                # Проверяем структуру данных
                if isinstance(hourly_data, dict):
                    if 'counts' in hourly_data:
                        hourly_counts = hourly_data['counts']
                    else:
                        hourly_counts = hourly_data
                    
                    if isinstance(hourly_counts, dict):
                        hours = [str(h) for h in hourly_counts.keys()]  # Конвертируем в строки
                        counts = list(hourly_counts.values())
                        
                        axes[0].bar(hours, counts)
                        axes[0].set_title('Активность по часам дня', fontsize=14, fontweight='bold')
                        axes[0].set_xlabel('Час дня')
                        axes[0].set_ylabel('Количество активностей')
            
            # 2. Распределение по дням недели
            if 'daily_distribution' in time_patterns:
                daily_data = time_patterns['daily_distribution']
                
                if isinstance(daily_data, dict):
                    if 'counts' in daily_data:
                        daily_counts = daily_data['counts']
                    else:
                        daily_counts = daily_data
                    
                    if isinstance(daily_counts, dict):
                        days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
                        days = [day for day in days_order if day in daily_counts]
                        counts = [daily_counts.get(day, 0) for day in days]
                        
                        axes[1].bar(days, counts)
                        axes[1].set_title('Активность по дням недели', fontsize=14, fontweight='bold')
                        axes[1].set_xlabel('День недели')
                        axes[1].set_ylabel('Количество активностей')
                        axes[1].tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            
            # Сохраняем график
            filepath = os.path.join(self.output_dir, 'time_patterns.png')
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close()
            
            return filepath
            
        except Exception as e:
            logger.error(f"Ошибка при создании графика временных паттернов: {e}")
            return ""
    
    def plot_correlations(self):
        """Визуализация корреляций между активностями и успеваемостью"""
        try:
            correlations = self.results.get('correlation_analysis', {})
            
            if not correlations:
                return ""
            
            # Получаем корреляции активностей с оценками
            activity_correlations = correlations.get('activity_grade_correlations', {})
            
            if not activity_correlations:
                return ""
            
            # Извлекаем коэффициенты корреляции
            activities = []
            corr_values = []
            
            for activity, data in activity_correlations.items():
                if isinstance(data, dict) and 'correlation' in data:
                    activities.append(activity)
                    corr_values.append(data['correlation'])
                elif isinstance(data, (int, float)):
                    activities.append(activity)
                    corr_values.append(data)
            
            if not activities:
                return ""
            
            # Создаем график
            fig, ax = plt.subplots(figsize=(10, 6))
            
            bars = ax.bar(activities, corr_values)
            
            # Раскрашиваем столбцы в зависимости от значения
            for bar, value in zip(bars, corr_values):
                if value > 0:
                    bar.set_color('green')
                else:
                    bar.set_color('red')
            
            ax.set_title('Корреляция активностей с успеваемостью', 
                        fontsize=14, fontweight='bold')
            ax.set_xlabel('Тип активности')
            ax.set_ylabel('Коэффициент корреляции')
            ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            ax.tick_params(axis='x', rotation=45)
            
            # Добавляем значения на столбцы
            for i, v in enumerate(corr_values):
                ax.text(i, v/2, f'{v:.3f}', ha='center', va='center', 
                       fontweight='bold', color='white')
            
            plt.tight_layout()
            
            # Сохраняем график
            filepath = os.path.join(self.output_dir, 'correlations.png')
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close()
            
            return filepath
            
        except Exception as e:
            logger.error(f"Ошибка при создании графика корреляций: {e}")
            return ""
    
    def plot_student_profiles(self):
        """Визуализация профилей студентов"""
        try:
            student_profiles = self.results.get('student_profiles', {})
            
            if len(student_profiles) < 2:
                return ""
            
            # Создаем радиальную диаграмму для нескольких студентов
            import numpy as np
            
            # Выбираем 6 случайных студентов для визуализации
            sample_students = list(student_profiles.keys())[:6]
            
            if len(sample_students) < 2:
                return ""
            
            # Создаем сетку графиков
            n_cols = 3
            n_rows = 2
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 10), 
                                    subplot_kw=dict(projection='polar'))
            
            # Преобразуем axes в плоский список для удобства
            if n_rows == 1:
                axes = [axes]
            if n_cols == 1:
                axes = [[ax] for ax in axes]
            
            for idx, student_id in enumerate(sample_students):
                if idx >= n_rows * n_cols:
                    break
                
                profile = student_profiles[student_id]
                activity_balance = profile.get('activity_balance', {})
                
                if not activity_balance:
                    continue
                
                row = idx // n_cols
                col = idx % n_cols
                ax = axes[row][col]
                
                # Подготовка данных для радиальной диаграммы
                categories = list(activity_balance.keys())
                values = list(activity_balance.values())
                
                # Дублируем первую точку для замыкания круга
                categories = categories + [categories[0]]
                values = values + [values[0]]
                
                # Создаем углы
                angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
                angles += angles[:1]
                
                # Рисуем радиальную диаграмму
                ax.plot(angles, values, 'o-', linewidth=2)
                ax.fill(angles, values, alpha=0.25)
                
                # Настраиваем график
                ax.set_xticks(angles[:-1])
                ax.set_xticklabels(categories[:-1], fontsize=8)
                ax.set_title(f'Студент {student_id}', fontsize=10, fontweight='bold')
                ax.grid(True)
            
            plt.suptitle('Профили активности студентов', fontsize=16, fontweight='bold')
            plt.tight_layout()
            
            # Сохраняем график
            filepath = os.path.join(self.output_dir, 'student_profiles.png')
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close()
            
            return filepath
            
        except Exception as e:
            logger.error(f"Ошибка при создании графика профилей студентов: {e}")
            return ""


if __name__ == "__main__":
    # Пример использования
    import sys
    sys.path.append('.')
    
    from parser import LMSLogParser
    from analyzer import LearningPathAnalyzer
    
    # Загрузка и анализ данных
    parser = LMSLogParser("data/sample_logs.csv")
    data = parser.parse()
    
    analyzer = LearningPathAnalyzer(data)
    results = analyzer.analyze_learning_patterns()
    
    # Визуализация
    visualizer = ResultsVisualizer(results)
    files = visualizer.create_dashboard()
    
    print(f"Созданы файлы:")
    for name, path in files.items():
        if path:
            print(f"  - {name}: {path}")

#!/usr/bin/env python3
"""
Генератор тестовых данных для Learning Path Analyzer
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import argparse
import os

def generate_sample_data(num_students=50, num_days=30, output_file="data/sample_logs.csv"):
    """
    Генерация реалистичных тестовых данных логов LMS
    
    Args:
        num_students: количество студентов
        num_days: количество дней данных
        output_file: путь к выходному файлу
    """
    np.random.seed(42)  # Для воспроизводимости
    
    print(f"Генерация данных для {num_students} студентов за {num_days} дней...")
    
    # Типы событий и их вероятности
    event_types = [
        ('login', 0.15),
        ('logout', 0.10),
        ('video_watch', 0.25),
        ('assignment_submit', 0.10),
        ('quiz_attempt', 0.15),
        ('forum_post', 0.10),
        ('reading', 0.10),
        ('download', 0.05)
    ]
    
    # Модули курса
    course_modules = [
        'Introduction',
        'Module1: Basics',
        'Module2: Advanced Topics',
        'Module3: Practical Applications',
        'Module4: Advanced Techniques',
        'Final Project',
        'Discussion Forum'
    ]
    
    # Уровни сложности модулей (влияет на оценки)
    module_difficulty = {
        'Introduction': 0.1,
        'Module1: Basics': 0.2,
        'Module2: Advanced Topics': 0.4,
        'Module3: Practical Applications': 0.6,
        'Module4: Advanced Techniques': 0.8,
        'Final Project': 0.9,
        'Discussion Forum': 0.0
    }
    
    records = []
    
    # Дата начала (60 дней назад от сегодня)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=num_days)
    
    # Генерация ID студентов
    student_ids = [f"ST{str(i).zfill(3)}" for i in range(1, num_students + 1)]
    
    # Базовые характеристики студентов
    student_profiles = {}
    for student_id in student_ids:
        # Уровень активности (0.5-1.5)
        activity_level = float(np.random.uniform(0.5, 1.5))
        
        # Базовая успеваемость (0.3-0.9)
        base_performance = float(np.random.uniform(0.3, 0.9))
        
        # Стиль обучения (утренний, дневной, вечерний)
        preferred_hour = int(np.random.choice([9, 14, 19], p=[0.3, 0.4, 0.3]))
        
        # Регулярность (консистентность)
        consistency = float(np.random.uniform(0.3, 0.9))
        
        student_profiles[student_id] = {
            'activity_level': activity_level,
            'base_performance': base_performance,
            'preferred_hour': preferred_hour,
            'consistency': consistency,
            'preferred_activity': np.random.choice(['video_watch', 'reading', 'quiz_attempt', 'forum_post'])
        }
    
    # Генерация событий
    total_events = 0
    
    for student_id in student_ids:
        profile = student_profiles[student_id]
        
        # Количество дней активности (зависит от консистентности)
        active_days = int(num_days * profile['consistency'])
        # Создаем список дат
        all_dates = pd.date_range(start_date, end_date, freq='D').date
        active_dates = np.random.choice(
            all_dates,
            size=min(active_days, len(all_dates)),
            replace=False
        )
        active_dates = sorted(active_dates)
        
        for current_date in active_dates:
            # Определяем, сколько событий в этот день
            base_events = np.random.poisson(3)  # В среднем 3 события в день
            events_today = max(1, int(base_events * profile['activity_level']))
            
            for event_num in range(events_today):
                # Время события (с учетом предпочтений студента)
                hour_variation = int(np.random.randint(-2, 3))
                event_hour = max(8, min(22, profile['preferred_hour'] + hour_variation))
                
                event_time = datetime.combine(
                    current_date,
                    datetime.min.time()
                ) + timedelta(
                    hours=int(event_hour),
                    minutes=int(np.random.randint(0, 60))
                )
                
                # Выбор типа события (с учетом предпочтений студента)
                event_choices = [et[0] for et in event_types]
                event_weights = [et[1] for et in event_types]
                
                # Увеличиваем вес предпочитаемой активности
                if profile['preferred_activity'] in event_choices:
                    preferred_idx = event_choices.index(profile['preferred_activity'])
                    event_weights[preferred_idx] *= 1.5
                
                # Нормализуем веса
                total_weight = sum(event_weights)
                event_weights = [w/total_weight for w in event_weights]
                
                event_type = np.random.choice(event_choices, p=event_weights)
                
                # Выбор модуля (прогресс по курсу)
                if event_type in ['assignment_submit', 'quiz_attempt']:
                    # Для оцениваемых заданий - более поздние модули
                    module_weights = [0.1, 0.2, 0.3, 0.2, 0.1, 0.1, 0.0]
                else:
                    # Для других активностей - равномернее
                    module_weights = [0.15, 0.2, 0.2, 0.15, 0.1, 0.1, 0.1]
                
                module = np.random.choice(course_modules, p=module_weights)
                
                # Генерация оценки (только для некоторых событий)
                grade = None
                if event_type in ['assignment_submit', 'quiz_attempt']:
                    # Базовая успеваемость студента
                    base_grade = profile['base_performance'] * 100
                    
                    # Влияние сложности модуля
                    difficulty = module_difficulty.get(module, 0.5)
                    difficulty_effect = (1 - difficulty) * 20  # Сложные модули снижают оценку
                    
                    # Случайная вариация
                    random_variation = float(np.random.normal(0, 10))
                    
                    # Время дня влияет на оценку (утро лучше)
                    time_effect = 0
                    if event_hour < 12:
                        time_effect = 5  # Утренние занятия эффективнее
                    elif event_hour > 20:
                        time_effect = -3  # Поздние вечерние хуже
                    
                    # Итоговая оценка
                    final_grade = base_grade + difficulty_effect + random_variation + time_effect
                    final_grade = max(40, min(100, final_grade))  # Ограничиваем диапазон
                    grade = int(round(final_grade))
                
                # Длительность события
                duration = None
                if event_type in ['video_watch', 'reading']:
                    duration = int(np.random.exponential(20)) + 5  # 5-60 минут
                elif event_type in ['assignment_submit', 'quiz_attempt']:
                    duration = int(np.random.exponential(40)) + 15  # 15-120 минут
                elif event_type == 'forum_post':
                    duration = int(np.random.exponential(10)) + 5  # 5-30 минут
                
                # Добавление записи
                records.append({
                    'timestamp': event_time,
                    'student_id': student_id,
                    'event_type': event_type,
                    'course_module': module,
                    'grade': grade,
                    'duration_minutes': duration
                })
                
                total_events += 1
    
    # Создание DataFrame
    df = pd.DataFrame(records)
    
    # Сортировка по времени
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Создание директории если нужно
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Сохранение в CSV
    df.to_csv(output_file, index=False)
    
    print(f"\n✅ Данные успешно сгенерированы!")
    print(f"📁 Файл: {output_file}")
    print(f"📊 Количество записей: {total_events:,}")
    print(f"👥 Уникальных студентов: {df['student_id'].nunique()}")
    print(f"📅 Период: {df['timestamp'].min().date()} - {df['timestamp'].max().date()}")
    print(f"📈 Дней данных: {df['timestamp'].dt.date.nunique()}")
    
    # Статистика по событиям
    print(f"\n📋 РАСПРЕДЕЛЕНИЕ СОБЫТИЙ:")
    event_counts = df['event_type'].value_counts()
    for event_type, count in event_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  • {event_type}: {count:,} ({percentage:.1f}%)")
    
    # Статистика по оценкам
    grades_df = df.dropna(subset=['grade'])
    if len(grades_df) > 0:
        print(f"\n🎯 СТАТИСТИКА ПО ОЦЕНКАМ:")
        print(f"  • Событий с оценками: {len(grades_df):,}")
        print(f"  • Средняя оценка: {float(grades_df['grade'].mean()):.1f}")
        print(f"  • Медианная оценка: {float(grades_df['grade'].median()):.1f}")
        print(f"  • Лучшая оценка: {float(grades_df['grade'].max()):.1f}")
        print(f"  • Худшая оценка: {float(grades_df['grade'].min()):.1f}")
    
    # Сохранение метаданных
    metadata_file = output_file.replace('.csv', '_metadata.txt')
    with open(metadata_file, 'w', encoding='utf-8') as f:
        f.write(f"Дата генерации: {datetime.now()}\n")
        f.write(f"Количество студентов: {num_students}\n")
        f.write(f"Количество дней: {num_days}\n")
        f.write(f"Всего записей: {len(df)}\n")
        f.write(f"\nПараметры генерации:\n")
        f.write(f"• Студенты имеют разные профили (активность, успеваемость, предпочтения)\n")
        f.write(f"• Учитывается сложность модулей\n")
        f.write(f"• Учитывается время суток\n")
        f.write(f"• Оценки зависят от профиля студента и сложности модуля\n")
    
    print(f"\n📝 Метаданные сохранены в: {metadata_file}")
    
    return df

def main():
    """Основная функция"""
    parser = argparse.ArgumentParser(
        description='Генератор реалистичных тестовых данных для анализа пути обучения'
    )
    
    parser.add_argument(
        '--students', '-s',
        type=int,
        default=50,
        help='Количество студентов (по умолчанию: 50)'
    )
    
    parser.add_argument(
        '--days', '-d',
        type=int,
        default=30,
        help='Количество дней данных (по умолчанию: 30)'
    )
    
    parser.add_argument(
        '--output', '-o',
        default='data/sample_logs.csv',
        help='Путь к выходному файлу (по умолчанию: data/sample_logs.csv)'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        help='Сид для воспроизводимости (по умолчанию: 42)'
    )
    
    args = parser.parse_args()
    
    if args.seed:
        np.random.seed(args.seed)
        print(f"Используется сид: {args.seed}")
    
    print("="*60)
    print("ГЕНЕРАТОР ТЕСТОВЫХ ДАННЫХ ДЛЯ LEARNING PATH ANALYZER")
    print("="*60)
    
    generate_sample_data(args.students, args.days, args.output)

if __name__ == "__main__":
    main()
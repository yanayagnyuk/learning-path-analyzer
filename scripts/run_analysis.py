#!/usr/bin/env python3
"""
Скрипт для запуска полного анализа пути обучения
"""

import argparse
import sys
import os
import logging
from datetime import datetime

# Добавляем корневую директорию в путь Python
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from src.parser import LMSLogParser
    from src.analyzer import LearningPathAnalyzer
    from src.visualizer import ResultsVisualizer
    print("✓ Модули успешно импортированы")
except ImportError as e:
    print(f"✗ Ошибка импорта: {e}")
    print("Проверьте, что файлы находятся в директории src/")
    sys.exit(1)

def setup_logging():
    """Настройка логирования"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f'analysis_{datetime.now():%Y%m%d_%H%M%S}.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def parse_arguments():
    """Парсинг аргументов командной строки"""
    parser = argparse.ArgumentParser(
        description='Learning Path Analyzer - анализ пути обучения студентов'
    )
    
    parser.add_argument(
        '--input', '-i',
        default='data/sample_logs.csv',
        help='Путь к CSV файлу с логами LMS (по умолчанию: data/sample_logs.csv)'
    )
    
    parser.add_argument(
        '--output', '-o',
        default='reports',
        help='Директория для сохранения отчетов (по умолчанию: reports)'
    )
    
    parser.add_argument(
        '--type', '-t',
        choices=['quick', 'full', 'advanced'],
        default='full',
        help='Тип анализа (quick, full, advanced)'
    )
    
    parser.add_argument(
        '--students',
        type=int,
        help='Ограничить анализ определенным количеством студентов'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Подробный вывод'
    )
    
    parser.add_argument(
        '--save-json',
        action='store_true',
        help='Сохранить результаты в JSON'
    )
    
    return parser.parse_args()

def main():
    """Основная функция"""
    args = parse_arguments()
    logger = setup_logging()
    
    print("="*60)
    print("LEARNING PATH ANALYZER - АНАЛИЗ ПУТИ ОБУЧЕНИЯ")
    print("="*60)
    
    try:
        # 1. Загрузка и парсинг данных
        logger.info(f"[ФАЙЛ] Загрузка данных из: {args.input}")
        if not os.path.exists(args.input):
            print(f"✗ Файл не найден: {args.input}")
            print("   Сначала сгенерируйте данные:")
            print("   python scripts/generate_sample_data.py")
            sys.exit(1)
        
        parser = LMSLogParser(args.input)
        data = parser.parse()
        
        # Отчет о данных
        stats = parser.get_summary_stats()
        quality = parser.get_data_quality_report()
        
        print(f"\n[ДАННЫЕ] ДАННЫЕ ЗАГРУЖЕНЫ:")
        print(f"   • Записей: {stats['basic']['total_records']:,}")
        print(f"   • Студентов: {stats['basic']['unique_students']}")
        print(f"   • Период: {stats['basic']['date_range']['start'].date()} - {stats['basic']['date_range']['end'].date()}")
        print(f"   • Событий с оценками: {stats['basic']['events_with_grade']}")
        print(f"   • Качество данных: {quality['overall_quality']['assessment']}")
        
        # Ограничение количества студентов если нужно
        if args.students:
            unique_students = data['student_id'].unique()[:args.students]
            data = data[data['student_id'].isin(unique_students)]
            print(f"   • Ограничено: {args.students} студентами")
        
        # 2. Анализ данных
        logger.info("[АНАЛИЗ] Начинаю анализ данных...")
        analyzer = LearningPathAnalyzer(data)
        
        if args.type == 'quick':
            print("\n[БЫСТРЫЙ] БЫСТРЫЙ АНАЛИЗ (основные метрики)...")
            results = {
                'student_profiles': analyzer._create_student_profiles(),
                'correlation_analysis': analyzer._analyze_real_correlations(),
                'basic_stats': stats
            }
        elif args.type == 'advanced':
            print("\n[РАСШИРЕННЫЙ] РАСШИРЕННЫЙ АНАЛИЗ (все метрики + ML)...")
            results = analyzer.analyze_learning_patterns()
        else:  # full
            print("\n[ПОЛНЫЙ] ПОЛНЫЙ АНАЛИЗ...")
            results = analyzer.analyze_learning_patterns()
        
        # 3. Генерация рекомендаций
        logger.info("[РЕКОМЕНДАЦИИ] Генерация рекомендаций...")
        recommendations = analyzer.generate_recommendations()
        results['recommendations'] = recommendations
        
        # 4. Визуализация
        logger.info("[ВИЗУАЛИЗАЦИЯ] Создание визуализаций...")
        os.makedirs(args.output, exist_ok=True)
        visualizer = ResultsVisualizer(results)
        created_files = visualizer.create_dashboard()
        
        # 5. Сохранение результатов
        if args.save_json:
            import json
            json_path = os.path.join(args.output, f"analysis_results_{datetime.now():%Y%m%d_%H%M%S}.json")
            with open(json_path, 'w', encoding='utf-8') as f:
                # Конвертируем несериализуемые объекты
                json_results = convert_to_serializable(results)
                json.dump(json_results, f, indent=2, ensure_ascii=False, default=str)
            print(f"   • JSON результаты: {json_path}")
        
        # 6. Вывод сводки
        print_results_summary(results, args.output)
        
        # 7. Сохранение текстового отчета
        save_detailed_report(results, args.output, stats)
        
        print(f"\n{'='*60}")
        print("✓ АНАЛИЗ УСПЕШНО ЗАВЕРШЕН!")
        print(f"{'='*60}")
        
    except Exception as e:
        logger.error(f"[ОШИБКА] Критическая ошибка: {e}", exc_info=True)
        print(f"\n✗ Ошибка при выполнении анализа: {e}")
        sys.exit(1)

def print_results_summary(results, output_dir):
    """Вывод сводки результатов"""
    import numpy as np
    
    print(f"\n{'='*60}")
    print("[РЕЗУЛЬТАТЫ] РЕЗУЛЬТАТЫ АНАЛИЗА")
    print(f"{'='*60}")
    
    # Основные метрики
    if 'student_profiles' in results:
        print(f"\n[СТУДЕНТЫ] СТУДЕНТЫ:")
        print(f"   • Проанализировано: {len(results['student_profiles'])}")
        
        # Статистика по оценкам
        grades = []
        for profile in results['student_profiles'].values():
            if 'performance_metrics' in profile and profile['performance_metrics']['avg_grade'] is not None:
                grades.append(profile['performance_metrics']['avg_grade'])
        
        if grades:
            print(f"   • Средняя оценка: {np.mean(grades):.1f}")
            print(f"   • Лучшая оценка: {max(grades):.1f}")
            print(f"   • Худшая оценка: {min(grades):.1f}")
    
    # Корреляции
    if 'correlation_analysis' in results:
        corr = results['correlation_analysis']
        if 'ranked_factors' in corr and corr['ranked_factors']:
            print(f"\n[ФАКТОРЫ] ТОП ФАКТОРЫ УСПЕВАЕМОСТИ:")
            for i, factor in enumerate(corr['ranked_factors'][:3], 1):
                corr_value = factor['correlation']
                significance = "(+)" if corr_value > 0 else "(-)"
                print(f"   {i}. {factor['factor']}: {corr_value:.3f} {significance}")
    
    # Кластеры
    if 'learning_clusters' in results and 'clusters' in results['learning_clusters']:
        clusters = results['learning_clusters']['clusters']
        print(f"\n[КЛАСТЕРЫ] СТИЛИ ОБУЧЕНИЯ (кластеры):")
        for cluster_id, cluster_info in clusters.items():
            if 'description' in cluster_info:
                print(f"   • {cluster_id}: {cluster_info['description']} ({cluster_info['size']} студентов)")
    
    # Рекомендации
    if 'recommendations' in results:
        total_recs = sum(len(r) for r in results['recommendations'].values())
        print(f"\n[РЕКОМЕНДАЦИИ] РЕКОМЕНДАЦИИ:")
        print(f"   • Сгенерировано: {total_recs} рекомендаций")
        
        # Примеры рекомендаций
        if results['recommendations']:
            sample_student = list(results['recommendations'].keys())[0]
            if results['recommendations'][sample_student]:
                print(f"   • Пример для студента {sample_student}:")
                for rec in results['recommendations'][sample_student][:2]:
                    print(f"     - {rec}")
    
    print(f"\n[ОТЧЕТЫ] ОТЧЕТЫ СОХРАНЕНЫ В: {output_dir}/")
    if os.path.exists(output_dir):
        for file_type in ['png', 'html', 'txt', 'json']:
            files = [f for f in os.listdir(output_dir) if f.endswith(f'.{file_type}')]
            if files:
                print(f"   • {file_type.upper()}: {len(files)} файлов")

def save_detailed_report(results, output_dir, stats):
    """Сохранение детального текстового отчета"""
    report_path = os.path.join(output_dir, f"detailed_report_{datetime.now():%Y%m%d_%H%M%S}.txt")
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("LEARNING PATH ANALYZER - ДЕТАЛЬНЫЙ ОТЧЕТ\n")
        f.write(f"Дата генерации: {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write("="*70 + "\n\n")
        
        # 1. Общая информация
        f.write("1. ОБЩАЯ ИНФОРМАЦИЯ\n")
        f.write("-"*40 + "\n")
        f.write(f"Всего записей: {stats['basic']['total_records']:,}\n")
        f.write(f"Уникальных студентов: {stats['basic']['unique_students']}\n")
        f.write(f"Период анализа: {stats['basic']['date_range']['start'].date()} - {stats['basic']['date_range']['end'].date()}\n")
        f.write(f"Дней данных: {stats['basic']['date_range_days']}\n")
        
        if 'grades' in stats and stats['grades']:
            f.write(f"\nОЦЕНКИ:\n")
            f.write(f"  Средняя оценка: {stats['grades']['avg_grade']}\n")
            f.write(f"  Медианная оценка: {stats['grades']['median_grade']}\n")
            f.write(f"  Лучшая оценка: {stats['grades']['max_grade']}\n")
            f.write(f"  Худшая оценка: {stats['grades']['min_grade']}\n")
        
        # 2. Анализ корреляций
        if 'correlation_analysis' in results:
            f.write("\n\n2. АНАЛИЗ КОРРЕЛЯЦИЙ\n")
            f.write("-"*40 + "\n")
            
            corr = results['correlation_analysis']
            if 'ranked_factors' in corr:
                f.write("Топ-5 факторов успеваемости:\n")
                for i, factor in enumerate(corr['ranked_factors'][:5], 1):
                    f.write(f"  {i}. {factor['factor']}: {factor['correlation']:.3f}\n")
        
        # 3. Кластерный анализ
        if 'learning_clusters' in results and 'clusters' in results['learning_clusters']:
            f.write("\n\n3. КЛАСТЕРНЫЙ АНАЛИЗ\n")
            f.write("-"*40 + "\n")
            
            clusters = results['learning_clusters']['clusters']
            for cluster_id, cluster_info in clusters.items():
                f.write(f"\n{cluster_id.upper()}:\n")
                f.write(f"  Количество студентов: {cluster_info['size']}\n")
                if 'description' in cluster_info:
                    f.write(f"  Описание: {cluster_info['description']}\n")
        
        # 4. Рекомендации (выборочно)
        if 'recommendations' in results:
            f.write("\n\n4. ПЕРСОНАЛИЗИРОВАННЫЕ РЕКОМЕНДАЦИИ\n")
            f.write("-"*40 + "\n")
            
            # Выбираем 5 случайных студентов для примера
            sample_students = list(results['recommendations'].keys())[:5]
            for student_id in sample_students:
                recs = results['recommendations'][student_id]
                if recs:
                    f.write(f"\nСтудент {student_id}:\n")
                    for rec in recs[:3]:  # Первые 3 рекомендации
                        f.write(f"  • {rec}\n")
    
    print(f"[ОТЧЕТ] Детальный отчет: {report_path}")

def convert_to_serializable(obj):
    """Конвертация объектов для сериализации в JSON"""
    import pandas as pd
    import numpy as np
    
    if isinstance(obj, (np.integer, np.floating)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    elif isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    elif hasattr(obj, '__dict__'):
        return convert_to_serializable(obj.__dict__)
    else:
        return str(obj)

if __name__ == "__main__":
    main()

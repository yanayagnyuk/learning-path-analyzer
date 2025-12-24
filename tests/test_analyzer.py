"""
Тесты для модуля анализа
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.analyzer import LearningPathAnalyzer

class TestLearningPathAnalyzer:
    """Тесты для класса LearningPathAnalyzer"""
    
    @pytest.fixture
    def sample_data(self):
        """Фикстура с тестовыми данными"""
        # Создаем тестовые данные
        dates = pd.date_range(start='2024-01-01', end='2024-01-10', freq='D')
        records = []
        
        for i in range(3):  # 3 студента
            student_id = f"ST{str(i+1).zfill(3)}"
            
            for date in dates:
                # Каждый студент делает 2-3 события в день
                for j in range(np.random.randint(2, 4)):
                    records.append({
                        'timestamp': date + timedelta(hours=np.random.randint(9, 18)),
                        'student_id': student_id,
                        'event_type': np.random.choice(
                            ['login', 'video_watch', 'reading', 'quiz_attempt'],
                            p=[0.2, 0.3, 0.3, 0.2]
                        ),
                        'course_module': f'Module{np.random.randint(1, 4)}',
                        'grade': np.random.randint(60, 100) if np.random.random() > 0.7 else None,
                        'duration_minutes': np.random.randint(5, 60)
                    })
        
        df = pd.DataFrame(records)
        
        # Добавляем необходимые вычисляемые колонки
        df['date'] = df['timestamp'].dt.date
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.day_name()
        df['is_weekend'] = df['timestamp'].dt.dayofweek >= 5
        
        return df
    
    def test_analyzer_initialization(self, sample_data):
        """Тест инициализации анализатора"""
        analyzer = LearningPathAnalyzer(sample_data)
        assert analyzer.data is not None
        assert len(analyzer.data) == len(sample_data)
    
    def test_create_student_profiles(self, sample_data):
        """Тест создания профилей студентов"""
        analyzer = LearningPathAnalyzer(sample_data)
        profiles = analyzer._create_student_profiles()
        
        # Проверки
        assert isinstance(profiles, dict)
        assert len(profiles) == 3  # 3 студента
        
        # Проверка структуры профиля
        for student_id, profile in profiles.items():
            assert 'total_events' in profile
            assert 'event_distribution' in profile
            assert 'avg_daily_events' in profile
            assert 'preferred_time' in profile
            assert 'activity_balance' in profile
            assert 'consistency_score' in profile
            
            # Проверка типов данных
            assert isinstance(profile['total_events'], int)
            assert isinstance(profile['event_distribution'], dict)
            assert isinstance(profile['avg_daily_events'], float)
    
    def test_analyze_correlations(self, sample_data):
        """Тест анализа корреляций"""
        analyzer = LearningPathAnalyzer(sample_data)
        correlations = analyzer._analyze_correlations()
        
        assert isinstance(correlations, dict)
        
        # Проверка что значения корреляций в правильном диапазоне
        for corr_value in correlations.values():
            if corr_value is not None:
                assert -1 <= corr_value <= 1
    
    def test_analyze_time_patterns(self, sample_data):
        """Тест анализа временных паттернов"""
        analyzer = LearningPathAnalyzer(sample_data)
        time_patterns = analyzer._analyze_time_patterns()
        
        assert isinstance(time_patterns, dict)
        assert 'hourly_distribution' in time_patterns
        assert 'daily_distribution' in time_patterns
        assert 'peak_hours' in time_patterns
        assert 'weekend_activity_ratio' in time_patterns
        
        # Проверка формата данных
        hourly_dist = time_patterns['hourly_distribution']
        assert isinstance(hourly_dist, dict)
        
        # Проверка что часы в правильном диапазоне
        for hour in hourly_dist.keys():
            assert 0 <= int(hour) <= 23
    
    def test_calculate_effectiveness(self, sample_data):
        """Тест расчета метрик эффективности"""
        analyzer = LearningPathAnalyzer(sample_data)
        effectiveness = analyzer._calculate_effectiveness()
        
        if effectiveness:  # Может быть пустым если нет оценок
            assert 'avg_grade' in effectiveness
            assert 'grade_std' in effectiveness
            assert 'completion_rate' in effectiveness
            
            # Проверка диапазонов
            assert 0 <= effectiveness['completion_rate'] <= 1
            if 'avg_grade' in effectiveness:
                assert 0 <= effectiveness['avg_grade'] <= 100
    
    def test_calculate_consistency(self, sample_data):
        """Тест расчета консистентности"""
        analyzer = LearningPathAnalyzer(sample_data)
        
        # Тестируем на данных одного студента
        student_data = sample_data[sample_data['student_id'] == 'ST001']
        consistency = analyzer._calculate_consistency(student_data)
        
        assert isinstance(consistency, float)
        assert 0 <= consistency <= 1
    
    def test_generate_recommendations(self, sample_data):
        """Тест генерации рекомендаций"""
        analyzer = LearningPathAnalyzer(sample_data)
        
        # Сначала создаем профили
        analyzer.student_profiles = analyzer._create_student_profiles()
        
        # Затем генерируем рекомендации
        recommendations = analyzer.generate_recommendations()
        
        assert isinstance(recommendations, dict)
        assert len(recommendations) == 3  # 3 студента
        
        # Проверка что рекомендации - это списки строк
        for student_recs in recommendations.values():
            assert isinstance(student_recs, list)
            if student_recs:  # Может быть пустым
                for rec in student_recs:
                    assert isinstance(rec, str)
    
    def test_full_analysis(self, sample_data):
        """Тест полного анализа"""
        analyzer = LearningPathAnalyzer(sample_data)
        results = analyzer.analyze_learning_patterns()
        
        # Проверка структуры результатов
        required_keys = [
            'student_profiles',
            'correlation_analysis',
            'time_patterns',
            'effectiveness_metrics',
            'learning_clusters'
        ]
        
        for key in required_keys:
            assert key in results
            assert results[key] is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

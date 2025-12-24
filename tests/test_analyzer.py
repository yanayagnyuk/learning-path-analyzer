"""
Тесты для модуля анализа
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Добавляем путь к src
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.analyzer import LearningPathAnalyzer


class TestLearningPathAnalyzer:
    """Тесты для класса LearningPathAnalyzer"""

    @pytest.fixture
    def sample_data(self):
        """Фикстура с тестовыми данными"""
        # Создаем тестовые данные
        dates = pd.date_range(start="2024-01-01", end="2024-01-10", freq="D")
        records = []

        for i in range(3):  # 3 студента
            student_id = f"ST{str(i+1).zfill(3)}"

            for date in dates:
                # Каждый студент делает 2-3 события в день
                for j in range(np.random.randint(2, 4)):
                    records.append(
                        {
                            "timestamp": date
                            + timedelta(hours=np.random.randint(9, 18)),
                            "student_id": student_id,
                            "event_type": np.random.choice(
                                ["login", "video_watch", "reading", "quiz_attempt"],
                                p=[0.2, 0.3, 0.3, 0.2],
                            ),
                            "course_module": f"Module{np.random.randint(1, 4)}",
                            "grade": (
                                np.random.randint(60, 100)
                                if np.random.random() > 0.7
                                else None
                            ),
                            "duration_minutes": np.random.randint(5, 60),
                        }
                    )

        df = pd.DataFrame(records)

        # Добавляем необходимые вычисляемые колонки (как делает парсер)
        df["date"] = df["timestamp"].dt.date
        df["hour"] = df["timestamp"].dt.hour
        df["day_of_week"] = df["timestamp"].dt.day_name()
        df["is_weekend"] = df["timestamp"].dt.dayofweek >= 5

        # Категоризация событий (как делает парсер)
        event_categories = {
            "login": "system",
            "video_watch": "content_consumption",
            "reading": "content_consumption",
            "quiz_attempt": "assessment",
        }
        df["event_category"] = df["event_type"].map(event_categories)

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

        # Проверка структуры профиля (с учетом новой структуры)
        for student_id, profile in profiles.items():
            assert "basic_metrics" in profile
            assert "event_distribution" in profile
            assert "time_patterns" in profile

            # Проверяем, что в basic_metrics есть total_events
            assert "total_events" in profile["basic_metrics"]
            assert isinstance(profile["basic_metrics"]["total_events"], int)

    def test_analyze_correlations(self, sample_data):
        """Тест анализа корреляций"""
        analyzer = LearningPathAnalyzer(sample_data)
        correlations = analyzer._analyze_real_correlations()

        assert isinstance(correlations, dict)

        # Проверяем наличие ожидаемых ключей
        assert "activity_grade_correlations" in correlations
        assert "time_grade_correlations" in correlations
        assert "engagement_grade_correlations" in correlations

    def test_analyze_time_patterns(self, sample_data):
        """Тест анализа временных паттернов"""
        analyzer = LearningPathAnalyzer(sample_data)
        time_patterns = analyzer._analyze_time_patterns()

        assert isinstance(time_patterns, dict)
        assert "hourly_distribution" in time_patterns
        assert "daily_distribution" in time_patterns
        assert "weekend_vs_weekday" in time_patterns

        # Проверяем структуру hourly_distribution
        hourly = time_patterns["hourly_distribution"]
        assert "counts" in hourly
        assert "percentages" in hourly
        assert "peak_hours" in hourly

    def test_calculate_effectiveness(self, sample_data):
        """Тест расчета метрик эффективности"""
        analyzer = LearningPathAnalyzer(sample_data)
        effectiveness = analyzer._calculate_effectiveness_metrics()

        assert isinstance(effectiveness, dict)
        assert "overall" in effectiveness
        assert "by_activity_type" in effectiveness
        assert "by_time_period" in effectiveness

    def test_calculate_consistency(self, sample_data):
        """Тест расчета консистентности"""
        analyzer = LearningPathAnalyzer(sample_data)

        # Тестируем на данных одного студента
        student_data = sample_data[sample_data["student_id"] == "ST001"]
        consistency = analyzer._calculate_real_consistency(student_data)

        # Проверяем, что результат является числом (int или float)
        assert isinstance(consistency, (int, float))
        # Проверяем, что значение в допустимом диапазоне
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
            # Может быть пустым, но если есть, то строки
            if student_recs:
                for rec in student_recs:
                    assert isinstance(rec, str)

    def test_full_analysis(self, sample_data):
        """Тест полного анализа"""
        analyzer = LearningPathAnalyzer(sample_data)
        results = analyzer.analyze_learning_patterns()

        # Проверка структуры результатов
        required_keys = [
            "student_profiles",
            "correlation_analysis",
            "time_patterns",
            "effectiveness_metrics",
            "learning_clusters",
        ]

        for key in required_keys:
            assert key in results
            assert results[key] is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

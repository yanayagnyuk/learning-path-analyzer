"""
Тесты для модуля парсинга
"""

import pytest
import pandas as pd
from datetime import datetime
import tempfile
import os
from src.parser import LMSLogParser


class TestLMSLogParser:
    """Тесты для класса LMSLogParser"""
    
    def test_parser_initialization(self):
        """Тест инициализации парсера"""
        parser = LMSLogParser("dummy.csv")
        assert parser.filepath == "dummy.csv"
        assert parser.data is None
    
    def test_parse_valid_csv(self):
        """Тест парсинга валидного CSV файла"""
        # Создаем временный CSV файл
        csv_content = """timestamp,student_id,event_type,course_module,grade,duration_minutes
2024-01-15 09:30:00,ST001,login,Introduction,,
2024-01-15 10:15:00,ST001,video_watch,Module1,,25
2024-01-16 14:20:00,ST001,assignment_submit,Module1,85,45"""
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write(csv_content)
            temp_path = f.name
        
        try:
            parser = LMSLogParser(temp_path)
            result = parser.parse()
            
            # Проверки
            assert isinstance(result, pd.DataFrame)
            assert len(result) == 3
            assert 'timestamp' in result.columns
            assert 'student_id' in result.columns
            assert 'event_type' in result.columns
            assert 'date' in result.columns  # Добавленное поле
            assert 'hour' in result.columns   # Добавленное поле
            
            # Проверка типов данных
            assert pd.api.types.is_datetime64_any_dtype(result['timestamp'])
            assert result['student_id'].iloc[0] == 'ST001'
            
        finally:
            os.unlink(temp_path)
    
    def test_parse_missing_required_column(self):
        """Тест парсинга CSV с отсутствующей обязательной колонкой"""
        csv_content = """timestamp,student_id,course_module,grade
2024-01-15 09:30:00,ST001,Introduction,"""
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write(csv_content)
            temp_path = f.name
        
        try:
            parser = LMSLogParser(temp_path)
            with pytest.raises(ValueError, match="Отсутствует обязательная колонка"):
                parser.parse()
        finally:
            os.unlink(temp_path)
    
    def test_get_summary_stats(self):
        """Тест получения сводной статистики"""
        csv_content = """timestamp,student_id,event_type,course_module,grade,duration_minutes
2024-01-15 09:30:00,ST001,login,Introduction,,
2024-01-15 10:15:00,ST001,video_watch,Module1,,25
2024-01-16 14:20:00,ST002,assignment_submit,Module1,85,45"""
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write(csv_content)
            temp_path = f.name
        
        try:
            parser = LMSLogParser(temp_path)
            data = parser.parse()
            stats = parser.get_summary_stats()
            
            # Проверки статистики
            assert stats['total_records'] == 3
            assert stats['unique_students'] == 2
            assert 'login' in stats['event_counts']
            assert stats['event_counts']['login'] == 1
            
            # Проверка структуры date_range
            assert 'start' in stats['date_range']
            assert 'end' in stats['date_range']
            
        finally:
            os.unlink(temp_path)
    
    def test_event_categorization(self):
        """Тест категоризации событий"""
        parser = LMSLogParser("dummy.csv")
        
        # Тестируем известные типы событий
        assert parser._categorize_event('login') == 'system'
        assert parser._categorize_event('video_watch') == 'content_consumption'
        assert parser._categorize_event('assignment_submit') == 'assessment'
        assert parser._categorize_event('forum_post') == 'social'
        
        # Тестируем неизвестный тип
        assert parser._categorize_event('unknown_event') == 'other'
    
    def test_preprocess_data(self):
        """Тест предобработки данных"""
        # Создаем тестовый DataFrame
        test_data = pd.DataFrame({
            'timestamp': pd.to_datetime(['2024-01-15 09:30:00', '2024-01-15 14:45:00']),
            'student_id': ['ST001', 'ST002'],
            'event_type': ['login', 'video_watch'],
            'grade': [None, 85],
            'duration_minutes': [None, 30]
        })
        
        parser = LMSLogParser("dummy.csv")
        processed = parser._preprocess_data(test_data)
        
        # Проверки
        assert 'date' in processed.columns
        assert 'hour' in processed.columns
        assert 'day_of_week' in processed.columns
        assert 'is_weekend' in processed.columns
        assert 'event_category' in processed.columns
        
        # Проверка заполнения пропущенных значений
        assert processed['duration_minutes'].isna().sum() == 0
        assert processed['duration_minutes'].iloc[0] == 0
        
        # Проверка сортировки
        assert processed['timestamp'].iloc[0] <= processed['timestamp'].iloc[1]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

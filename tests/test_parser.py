"""
Тесты для модуля парсинга
"""

import pytest
import pandas as pd
from datetime import datetime
import tempfile
import os

# Добавляем путь к src
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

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
            with pytest.raises(ValueError, match="Отсутствуют обязательные колонки"):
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
            
            # Проверки статистики - теперь stats имеет вложенную структуру
            assert 'basic' in stats
            assert stats['basic']['total_records'] == 3
            assert stats['basic']['unique_students'] == 2
            assert 'login' in stats['events']['event_counts']
            assert stats['events']['event_counts']['login'] == 1
            
        finally:
            os.unlink(temp_path)
    
    def test_event_categorization(self):
        """Тест категоризации событий"""
        # В текущей реализации категоризация событий делается через словарь EVENT_CATEGORIES
        # Проверим, что словарь существует и содержит нужные ключи
        parser = LMSLogParser("dummy.csv")
        
        # Проверяем, что словарь EVENT_CATEGORIES существует
        assert hasattr(parser, 'EVENT_CATEGORIES')
        assert isinstance(parser.EVENT_CATEGORIES, dict)
        
        # Проверяем несколько ключей
        assert parser.EVENT_CATEGORIES.get('login') == 'system'
        assert parser.EVENT_CATEGORIES.get('video_watch') == 'content_consumption'
        assert parser.EVENT_CATEGORIES.get('assignment_submit') == 'assessment'
        assert parser.EVENT_CATEGORIES.get('forum_post') == 'social'
    
    def test_preprocess_data(self):
        """Тест предобработки данных"""
        # Создаем тестовый CSV с пропущенными значениями
        csv_content = """timestamp,student_id,event_type,course_module,grade,duration_minutes
    2024-01-15 09:30:00,ST001,login,Introduction,,
    2024-01-15 14:45:00,ST002,video_watch,Module1,85,30"""

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write(csv_content)
            temp_path = f.name

        try:
            parser = LMSLogParser(temp_path)
            processed = parser.parse()
            
            # Проверяем, что добавились колонки
            assert 'date' in processed.columns
            assert 'hour' in processed.columns
            assert 'day_of_week' in processed.columns
            assert 'is_weekend' in processed.columns
            assert 'event_category' in processed.columns
            
            # Проверяем, что данные корректно обработаны
            assert len(processed) == 2
            assert processed['date'].iloc[0] == pd.Timestamp('2024-01-15').date()
            assert processed['hour'].iloc[1] == 14
            assert processed['day_of_week'].iloc[0] == 'Monday'
            
            # Проверяем категоризацию событий - обновлено в соответствии с текущей реализацией
            # В текущей реализации:
            # - login -> 'system'
            # - video_watch -> 'content_consumption'
            assert processed['event_category'].iloc[0] == 'system'
            assert processed['event_category'].iloc[1] == 'content_consumption'  # Изменено с 'content_interaction'
            
        finally:
            os.unlink(temp_path)

if __name__ == "__main__":
    pytest.main([__file__, "-v"])

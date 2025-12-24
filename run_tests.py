#!/usr/bin/env python3
"""
Скрипт для запуска всех тестов проекта
"""

import sys
import os

# Добавляем корневую директорию в путь
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def run_tests():
    """Запуск тестов напрямую через pytest"""
    print("Запуск тестов проекта Learning Path Analyzer...")
    print("="*60)
    
    try:
        import pytest
        
        # Запускаем pytest напрямую
        exit_code = pytest.main([
            "tests/", 
            "-v",
            "--tb=short",  # короткий формат traceback
            "-W", "ignore::RuntimeWarning",  # игнорируем warnings
        ])
        
        print("="*60)
        if exit_code == 0:
            print("[УСПЕХ] Все тесты пройдены успешно!")
        else:
            print("[ОШИБКА] Тесты не пройдены!")
            sys.exit(exit_code)
            
    except ImportError as e:
        print(f"[ОШИБКА] Не удалось импортировать pytest: {e}")
        print("Установите pytest: pip install pytest")
        sys.exit(1)

if __name__ == "__main__":
    run_tests()

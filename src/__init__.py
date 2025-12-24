"""
Learning Path Analyzer - анализатор пути обучения студентов
"""

from .parser import LMSLogParser
from .analyzer import LearningPathAnalyzer
from .visualizer import ResultsVisualizer

__version__ = "1.0.0"
__all__ = ["LMSLogParser", "LearningPathAnalyzer", "ResultsVisualizer"]

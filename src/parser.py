"""
Модуль для парсинга CSV логов LMS систем с улучшенной обработкой
"""

import pandas as pd
from typing import Dict, List, Any
from datetime import datetime
import logging
import numpy as np

logger = logging.getLogger(__name__)


class LMSLogParser:
    """Парсер логов систем управления обучением с расширенной обработкой"""

    # Поддерживаемые типы событий и их категории
    EVENT_CATEGORIES = {
        "login": "system",
        "logout": "system",
        "video_watch": "content_consumption",
        "reading": "content_consumption",
        "download": "content_consumption",
        "page_view": "navigation",
        "assignment_submit": "assessment",
        "quiz_attempt": "assessment",
        "forum_post": "social",
        "forum_view": "social",
        "forum_reply": "social",
        "message_send": "communication",
        "resource_view": "content_consumption",
    }

    # Активности, которые могут иметь оценки
    GRADED_ACTIVITIES = ["assignment_submit", "quiz_attempt"]

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.data = None
        self.summary_stats = {}

    def parse(self) -> pd.DataFrame:
        """Парсинг CSV файла с расширенной предобработкой"""
        logger.info(f"Начинаю расширенный парсинг файла: {self.filepath}")

        try:
            # Чтение CSV с автоматическим определением разделителя
            try:
                df = pd.read_csv(self.filepath, parse_dates=["timestamp"])
            except:
                # Пробуем другие возможные названия столбца времени
                time_columns = ["time", "datetime", "date_time", "created_at"]
                for col in time_columns:
                    if col in pd.read_csv(self.filepath, nrows=1).columns:
                        df = pd.read_csv(self.filepath, parse_dates=[col])
                        df.rename(columns={col: "timestamp"}, inplace=True)
                        break
                else:
                    raise ValueError("Не найден столбец с временными метками")

            # Валидация данных
            self._validate_and_clean(df)

            # Расширенная предобработка
            df = self._enhanced_preprocessing(df)

            # Дополнительные вычисления
            df = self._calculate_derived_metrics(df)

            self.data = df
            self.summary_stats = self._calculate_detailed_stats(df)

            logger.info(f"Парсинг завершен. Загружено {len(df)} записей")
            logger.info(
                f"Статистика: {self.summary_stats['basic']['unique_students']} студентов, "
                f"{self.summary_stats['basic']['date_range_days']} дней"
            )

            return df

        except Exception as e:
            logger.error(f"Ошибка при парсинге файла: {e}", exc_info=True)
            raise

    def _validate_and_clean(self, df: pd.DataFrame) -> None:
        """Валидация и очистка данных"""
        required_columns = ["timestamp", "student_id", "event_type"]

        # Проверка обязательных колонок
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Отсутствуют обязательные колонки: {missing_columns}")

        # Проверка и очистка student_id
        if df["student_id"].isna().any():
            logger.warning(
                f"Найдены пустые student_id: {df['student_id'].isna().sum()}"
            )
            df = df.dropna(subset=["student_id"])

        # Проверка и очистка event_type
        if df["event_type"].isna().any():
            logger.warning(
                f"Найдены пустые event_type: {df['event_type'].isna().sum()}"
            )
            df = df.dropna(subset=["event_type"])

        # Проверка timestamp
        if df["timestamp"].isna().any():
            logger.warning(f"Найдены пустые timestamp: {df['timestamp'].isna().sum()}")
            df = df.dropna(subset=["timestamp"])

        # Приведение типов
        df["student_id"] = df["student_id"].astype(str)
        df["event_type"] = df["event_type"].astype(str)

        # Проверка на дубликаты
        duplicate_count = df.duplicated().sum()
        if duplicate_count > 0:
            logger.warning(f"Найдено {duplicate_count} дубликатов. Удаляю...")
            df = df.drop_duplicates()

    def _enhanced_preprocessing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Расширенная предобработка данных"""
        # Сортировка по времени
        df = df.sort_values("timestamp").reset_index(drop=True)

        # Базовые временные метрики
        df["date"] = df["timestamp"].dt.date
        df["hour"] = df["timestamp"].dt.hour
        df["day_of_week"] = df["timestamp"].dt.day_name()
        df["day_of_month"] = df["timestamp"].dt.day
        df["month"] = df["timestamp"].dt.month
        df["week_of_year"] = df["timestamp"].dt.isocalendar().week
        df["is_weekend"] = df["timestamp"].dt.dayofweek >= 5

        # Временные периоды дня
        df["time_period"] = pd.cut(
            df["hour"],
            bins=[0, 6, 12, 18, 24],
            labels=["night", "morning", "afternoon", "evening"],
            include_lowest=True,
        )

        # Категоризация событий
        df["event_category"] = df["event_type"].map(
            lambda x: self.EVENT_CATEGORIES.get(x, "other")
        )

        # Обработка оценок
        if "grade" in df.columns:
            # Конвертация в числовой формат
            df["grade"] = pd.to_numeric(df["grade"], errors="coerce")

            # Проверка на корректный диапазон оценок (0-100 или 0-10)
            if df["grade"].max() <= 10:
                df["grade"] = df["grade"] * 10  # Нормализуем к 100-балльной системе

            # Ограничение диапазона
            df["grade"] = df["grade"].clip(0, 100)

        # Обработка длительности
        if "duration_minutes" in df.columns:
            df["duration_minutes"] = pd.to_numeric(
                df["duration_minutes"], errors="coerce"
            )
            # Замена отрицательных значений
            df["duration_minutes"] = df["duration_minutes"].apply(
                lambda x: x if x >= 0 else np.nan
            )
            # Заполнение пропусков медианой по типу события
            for event_type in df["event_type"].unique():
                mask = df["event_type"] == event_type
                median_val = df.loc[mask, "duration_minutes"].median()
                if not pd.isna(median_val):
                    df.loc[mask, "duration_minutes"] = df.loc[
                        mask, "duration_minutes"
                    ].fillna(median_val)

        # Добавление флагов для важных событий
        df["is_graded_activity"] = df["event_type"].isin(self.GRADED_ACTIVITIES)
        df["is_content_consumption"] = df["event_category"] == "content_consumption"
        df["is_assessment"] = df["event_category"] == "assessment"
        df["is_social"] = df["event_category"] == "social"

        # Вычисление времени до следующего события (для анализа сессий)
        df["next_event_time"] = df["timestamp"].shift(-1)
        df["time_to_next_event"] = (
            df["next_event_time"] - df["timestamp"]
        ).dt.total_seconds() / 60

        return df

    def _calculate_derived_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Вычисление производных метрик"""
        # Интенсивность обучения по дням
        daily_counts = (
            df.groupby(["student_id", "date"]).size().reset_index(name="daily_events")
        )
        df = df.merge(daily_counts, on=["student_id", "date"], how="left")

        # Активность по дням недели
        weekday_activity = (
            df.groupby(["student_id", "day_of_week"]).size().unstack(fill_value=0)
        )
        # Можно добавить дополнительные метрики...

        return df

    def _calculate_detailed_stats(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Расчет детальной статистики"""
        basic_stats = {
            "total_records": len(df),
            "unique_students": df["student_id"].nunique(),
            "date_range": {
                "start": df["timestamp"].min(),
                "end": df["timestamp"].max(),
            },
            "date_range_days": (df["timestamp"].max() - df["timestamp"].min()).days + 1,
            "event_types_count": df["event_type"].nunique(),
            "events_with_grade": (
                df["grade"].notna().sum() if "grade" in df.columns else 0
            ),
            "events_with_duration": (
                df["duration_minutes"].notna().sum()
                if "duration_minutes" in df.columns
                else 0
            ),
        }

        # Статистика по событиям
        event_stats = {
            "event_counts": df["event_type"].value_counts().to_dict(),
            "event_percentages": (df["event_type"].value_counts(normalize=True) * 100)
            .round(2)
            .to_dict(),
            "category_counts": (
                df["event_category"].value_counts().to_dict()
                if "event_category" in df.columns
                else {}
            ),
            "top_5_events": df["event_type"].value_counts().head(5).to_dict(),
        }

        # Статистика по времени
        time_stats = {}
        if "hour" in df.columns:
            time_stats["hourly_distribution"] = (
                df["hour"].value_counts().sort_index().to_dict()
            )
            time_stats["busiest_hour"] = (
                df["hour"].mode().iloc[0] if len(df) > 0 else None
            )

        if "day_of_week" in df.columns:
            day_order = [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ]
            day_counts = df["day_of_week"].value_counts()
            day_counts = day_counts.reindex(day_order, fill_value=0)
            time_stats["daily_distribution"] = day_counts.to_dict()
            time_stats["busiest_day"] = (
                day_counts.idxmax() if len(day_counts) > 0 else None
            )

        # Статистика по студентам
        student_stats = (
            df.groupby("student_id")
            .agg({"timestamp": ["count", "min", "max"]})
            .reset_index()
        )

        student_stats.columns = [
            "student_id",
            "event_count",
            "first_activity",
            "last_activity",
        ]
        student_stats["activity_days"] = student_stats.apply(
            lambda row: (row["last_activity"] - row["first_activity"]).days + 1, axis=1
        )
        student_stats["events_per_day"] = (
            student_stats["event_count"] / student_stats["activity_days"]
        )

        student_summary = {
            "avg_events_per_student": student_stats["event_count"].mean(),
            "median_events_per_student": student_stats["event_count"].median(),
            "avg_activity_days": student_stats["activity_days"].mean(),
            "most_active_student": (
                {
                    "student_id": student_stats.loc[
                        student_stats["event_count"].idxmax(), "student_id"
                    ],
                    "event_count": int(student_stats["event_count"].max()),
                }
                if len(student_stats) > 0
                else None
            ),
            "student_activity_distribution": {
                "low (<10 events)": len(
                    student_stats[student_stats["event_count"] < 10]
                ),
                "medium (10-50 events)": len(
                    student_stats[
                        (student_stats["event_count"] >= 10)
                        & (student_stats["event_count"] < 50)
                    ]
                ),
                "high (>=50 events)": len(
                    student_stats[student_stats["event_count"] >= 50]
                ),
            },
        }

        # Статистика по оценкам (если есть)
        grade_stats = {}
        if "grade" in df.columns and df["grade"].notna().any():
            grade_data = df.dropna(subset=["grade"])
            grade_stats = {
                "avg_grade": round(grade_data["grade"].mean(), 2),
                "median_grade": round(grade_data["grade"].median(), 2),
                "grade_std": (
                    round(grade_data["grade"].std(), 2) if len(grade_data) > 1 else 0
                ),
                "min_grade": int(grade_data["grade"].min()),
                "max_grade": int(grade_data["grade"].max()),
                "grade_distribution": {
                    "excellent (>=90)": len(grade_data[grade_data["grade"] >= 90]),
                    "good (75-89)": len(
                        grade_data[
                            (grade_data["grade"] >= 75) & (grade_data["grade"] < 90)
                        ]
                    ),
                    "satisfactory (60-74)": len(
                        grade_data[
                            (grade_data["grade"] >= 60) & (grade_data["grade"] < 75)
                        ]
                    ),
                    "unsatisfactory (<60)": len(grade_data[grade_data["grade"] < 60]),
                },
            }

        return {
            "basic": basic_stats,
            "events": event_stats,
            "time": time_stats,
            "students": student_summary,
            "grades": grade_stats,
        }

    def get_summary_stats(self) -> Dict[str, Any]:
        """Получение сводной статистики"""
        if self.data is None:
            raise ValueError("Данные еще не загружены. Сначала вызовите parse()")

        return self.summary_stats

    def get_data_quality_report(self) -> Dict[str, Any]:
        """Отчет о качестве данных"""
        if self.data is None:
            raise ValueError("Данные еще не загружены")

        df = self.data

        quality_report = {"completeness": {}, "consistency": {}, "validity": {}}

        # Полнота данных
        for column in df.columns:
            missing_count = df[column].isna().sum()
            missing_percentage = (missing_count / len(df)) * 100
            quality_report["completeness"][column] = {
                "total": len(df),
                "missing": missing_count,
                "missing_percentage": round(missing_percentage, 2),
                "status": (
                    "good"
                    if missing_percentage < 5
                    else "warning" if missing_percentage < 20 else "critical"
                ),
            }

        # Консистентность данных
        if "student_id" in df.columns:
            unique_students = df["student_id"].nunique()
            quality_report["consistency"]["student_id"] = {
                "unique_values": unique_students,
                "most_common": (
                    df["student_id"].value_counts().iloc[0]
                    if unique_students > 0
                    else None
                ),
                "most_common_count": (
                    df["student_id"].value_counts().iloc[0]
                    if unique_students > 0
                    else 0
                ),
            }

        if "event_type" in df.columns:
            unknown_events = set(df["event_type"].unique()) - set(
                self.EVENT_CATEGORIES.keys()
            )
            quality_report["consistency"]["event_type"] = {
                "unique_types": df["event_type"].nunique(),
                "unknown_types": list(unknown_events)[:10],  # Ограничим вывод
                "unknown_count": len(unknown_events),
            }

        # Валидность данных
        if "timestamp" in df.columns:
            invalid_dates = df[df["timestamp"].isna()].shape[0]
            future_dates = df[df["timestamp"] > datetime.now()].shape[0]

            quality_report["validity"]["timestamp"] = {
                "invalid_count": invalid_dates,
                "future_dates_count": future_dates,
                "date_range": {
                    "min": df["timestamp"].min(),
                    "max": df["timestamp"].max(),
                },
            }

        if "grade" in df.columns:
            valid_grades = df["grade"].notna().sum()
            invalid_grades = df["grade"].isna().sum()
            out_of_range = df[(df["grade"] < 0) | (df["grade"] > 100)].shape[0]

            quality_report["validity"]["grade"] = {
                "valid_count": valid_grades,
                "invalid_count": invalid_grades,
                "out_of_range_count": out_of_range,
                "range": {
                    "min": df["grade"].min() if valid_grades > 0 else None,
                    "max": df["grade"].max() if valid_grades > 0 else None,
                },
            }

        # Общая оценка качества
        total_issues = sum(
            1
            for col_report in quality_report["completeness"].values()
            if col_report["status"] in ["warning", "critical"]
        )

        quality_report["overall_quality"] = {
            "score": max(0, 100 - total_issues * 10),  # Упрощенная оценка
            "issues_count": total_issues,
            "assessment": (
                "excellent"
                if total_issues == 0
                else (
                    "good"
                    if total_issues <= 2
                    else "fair" if total_issues <= 5 else "poor"
                )
            ),
        }

        return quality_report


if __name__ == "__main__":
    # Пример использования с расширенной обработкой
    parser = LMSLogParser("data/sample_logs.csv")
    data = parser.parse()

    stats = parser.get_summary_stats()
    quality = parser.get_data_quality_report()

    print(f"Расширенный парсинг завершен:")
    print(f"- Записей: {stats['basic']['total_records']}")
    print(f"- Студентов: {stats['basic']['unique_students']}")
    print(f"- Типов событий: {stats['basic']['event_types_count']}")
    print(f"- Качество данных: {quality['overall_quality']['assessment']}")

    if "grades" in stats and stats["grades"]:
        print(f"- Средняя оценка: {stats['grades']['avg_grade']}")

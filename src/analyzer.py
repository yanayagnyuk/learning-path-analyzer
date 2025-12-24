"""
Модуль анализа паттернов обучения с реальными вычислениями
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
from datetime import datetime, timedelta
import logging
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class LearningPathAnalyzer:
    """Анализатор путей обучения студентов с реальным анализом данных"""

    def __init__(self, data: pd.DataFrame):
        """
        Инициализация анализатора

        Args:
            data: DataFrame с логами LMS, предобработанный парсером
        """
        self.data = data
        self.student_profiles = {}

    def analyze_learning_patterns(self) -> Dict[str, Any]:
        """
        Основной анализ паттернов обучения с реальными вычислениями

        Returns:
            Словарь с результатами анализа
        """
        logger.info("Начинаю реальный анализ паттернов обучения...")

        # Сначала создаем профили студентов
        self.student_profiles = self._create_student_profiles()

        # Затем выполняем различные анализы
        results = {
            "student_profiles": self.student_profiles,
            "correlation_analysis": self._analyze_real_correlations(),
            "time_patterns": self._analyze_time_patterns(),
            "effectiveness_metrics": self._calculate_effectiveness_metrics(),
            "learning_clusters": self._identify_learning_clusters(),
            "weekday_weekend_comparison": self._compare_weekday_weekend(),
            "performance_prediction": self._predict_performance_factors(),
        }

        logger.info("Реальный анализ завершен")
        return results

    def _create_student_profiles(self) -> Dict[str, Dict]:
        """Создание детальных профилей студентов на основе реальных данных"""
        profiles = {}

        for student_id, student_data in self.data.groupby("student_id"):
            # Базовые метрики
            total_events = len(student_data)
            unique_days = student_data["date"].nunique()

            # Распределение событий
            event_counts = student_data["event_type"].value_counts().to_dict()

            # Активность по времени
            hourly_dist = student_data["hour"].value_counts().to_dict()
            peak_hour = max(hourly_dist, key=hourly_dist.get) if hourly_dist else None

            # Оценки (если есть)
            grades_data = student_data.dropna(subset=["grade"])
            has_grades = len(grades_data) > 0

            # Длительность активностей
            duration_data = student_data.dropna(subset=["duration_minutes"])
            total_duration = duration_data["duration_minutes"].sum()
            avg_duration = (
                duration_data["duration_minutes"].mean()
                if len(duration_data) > 0
                else 0
            )

            # Консистентность
            consistency = self._calculate_real_consistency(student_data)

            # Баланс активностей
            activity_balance = self._calculate_activity_balance(student_data)

            # Категории событий
            if "event_category" in student_data.columns:
                category_dist = student_data["event_category"].value_counts().to_dict()
            else:
                category_dist = {}

            profile = {
                "basic_metrics": {
                    "total_events": total_events,
                    "unique_days": unique_days,
                    "events_per_day": (
                        total_events / unique_days if unique_days > 0 else 0
                    ),
                    "has_grades": has_grades,
                },
                "event_distribution": event_counts,
                "category_distribution": category_dist,
                "time_patterns": {
                    "peak_hour": peak_hour,
                    "hourly_distribution": hourly_dist,
                    "preferred_time": self._identify_preferred_time_span(student_data),
                    "weekend_ratio": (
                        len(student_data[student_data["is_weekend"]]) / total_events
                        if total_events > 0
                        else 0
                    ),
                },
                "performance_metrics": {
                    "avg_grade": grades_data["grade"].mean() if has_grades else None,
                    "grade_std": (
                        grades_data["grade"].std() if len(grades_data) > 1 else None
                    ),
                    "grade_range": (
                        {
                            "min": grades_data["grade"].min() if has_grades else None,
                            "max": grades_data["grade"].max() if has_grades else None,
                        }
                        if has_grades
                        else None
                    ),
                },
                "engagement_metrics": {
                    "total_duration_minutes": total_duration,
                    "avg_duration_per_event": avg_duration,
                    "consistency_score": consistency,
                    "activity_balance_score": self._calculate_balance_score(
                        activity_balance
                    ),
                },
                "activity_balance": activity_balance,
            }

            profiles[student_id] = profile

        return profiles

    def _analyze_real_correlations(self) -> Dict[str, Any]:
        """Анализ реальных корреляций между активностями и успеваемостью"""
        correlations = {
            "activity_grade_correlations": {},
            "time_grade_correlations": {},
            "engagement_grade_correlations": {},
        }

        # Создаем сводную таблицу по студентам
        student_stats = []

        for student_id, student_data in self.data.groupby("student_id"):
            stats_row = {"student_id": student_id}

            # Считаем количество каждого типа события
            for event_type in [
                "video_watch",
                "reading",
                "quiz_attempt",
                "forum_post",
                "assignment_submit",
            ]:
                if event_type in student_data["event_type"].values:
                    count = len(student_data[student_data["event_type"] == event_type])
                    stats_row[f"count_{event_type}"] = count
                else:
                    stats_row[f"count_{event_type}"] = 0

            # Общее количество активностей
            stats_row["total_activities"] = len(student_data)

            # Суммарная длительность
            duration_data = student_data.dropna(subset=["duration_minutes"])
            stats_row["total_duration"] = duration_data["duration_minutes"].sum()

            # Средняя оценка
            grades_data = student_data.dropna(subset=["grade"])
            if len(grades_data) > 0:
                stats_row["avg_grade"] = grades_data["grade"].mean()
            else:
                stats_row["avg_grade"] = None

            student_stats.append(stats_row)

        df_stats = pd.DataFrame(student_stats)

        # Убираем студентов без оценок
        df_with_grades = df_stats.dropna(subset=["avg_grade"])

        if len(df_with_grades) < 2:
            logger.warning("Недостаточно данных для анализа корреляций")
            return correlations

        # Корреляции активностей с оценками
        activity_columns = [
            col for col in df_with_grades.columns if col.startswith("count_")
        ]

        for activity_col in activity_columns:
            activity_name = activity_col.replace("count_", "")
            try:
                corr = df_with_grades[activity_col].corr(df_with_grades["avg_grade"])
                if not pd.isna(corr):
                    correlations["activity_grade_correlations"][activity_name] = {
                        "correlation": round(corr, 3),
                        "significance": self._calculate_significance(
                            corr, len(df_with_grades)
                        ),
                    }
            except:
                continue

        # Корреляции с общей активностью и временем
        try:
            total_activities_corr = df_with_grades["total_activities"].corr(
                df_with_grades["avg_grade"]
            )
            if not pd.isna(total_activities_corr):
                correlations["engagement_grade_correlations"]["total_activities"] = {
                    "correlation": round(total_activities_corr, 3),
                    "significance": self._calculate_significance(
                        total_activities_corr, len(df_with_grades)
                    ),
                }
        except:
            pass

        try:
            duration_corr = df_with_grades["total_duration"].corr(
                df_with_grades["avg_grade"]
            )
            if not pd.isna(duration_corr):
                correlations["engagement_grade_correlations"]["total_duration"] = {
                    "correlation": round(duration_corr, 3),
                    "significance": self._calculate_significance(
                        duration_corr, len(df_with_grades)
                    ),
                }
        except:
            pass

        # Анализ временных паттернов
        time_correlations = self._analyze_time_grade_correlations()
        correlations["time_grade_correlations"] = time_correlations

        # Ранжирование факторов
        all_correlations = []
        for category in [
            "activity_grade_correlations",
            "engagement_grade_correlations",
        ]:
            for factor, data in correlations[category].items():
                all_correlations.append(
                    {
                        "factor": factor,
                        "correlation": data["correlation"],
                        "category": category.replace("_correlations", ""),
                    }
                )

        # Сортируем по абсолютному значению корреляции
        all_correlations.sort(key=lambda x: abs(x["correlation"]), reverse=True)
        correlations["ranked_factors"] = all_correlations[:5]  # Топ-5 факторов

        return correlations

    def _analyze_time_grade_correlations(self) -> Dict[str, Any]:
        """Анализ корреляций между временными паттернами и успеваемостью"""
        time_correlations = {}

        student_time_stats = []

        for student_id, student_data in self.data.groupby("student_id"):
            stats_row = {"student_id": student_id}

            # Средний час активности
            if "hour" in student_data.columns:
                stats_row["avg_hour"] = student_data["hour"].mean()

            # Активность в разные периоды дня
            if "hour" in student_data.columns:
                morning = len(
                    student_data[
                        (student_data["hour"] >= 6) & (student_data["hour"] < 12)
                    ]
                ) / len(student_data)
                afternoon = len(
                    student_data[
                        (student_data["hour"] >= 12) & (student_data["hour"] < 18)
                    ]
                ) / len(student_data)
                evening = len(
                    student_data[
                        (student_data["hour"] >= 18) & (student_data["hour"] < 24)
                    ]
                ) / len(student_data)

                stats_row["morning_ratio"] = morning
                stats_row["afternoon_ratio"] = afternoon
                stats_row["evening_ratio"] = evening

            # Соотношение выходные/будни
            if "is_weekend" in student_data.columns:
                weekend_ratio = (
                    len(student_data[student_data["is_weekend"]]) / len(student_data)
                    if len(student_data) > 0
                    else 0
                )
                stats_row["weekend_ratio"] = weekend_ratio

            # Средняя оценка
            grades_data = student_data.dropna(subset=["grade"])
            if len(grades_data) > 0:
                stats_row["avg_grade"] = grades_data["grade"].mean()

            student_time_stats.append(stats_row)

        df_time_stats = pd.DataFrame(student_time_stats)
        df_with_grades = df_time_stats.dropna(subset=["avg_grade"])

        if len(df_with_grades) < 2:
            return time_correlations

        # Анализ корреляций
        time_columns = [
            "avg_hour",
            "morning_ratio",
            "afternoon_ratio",
            "evening_ratio",
            "weekend_ratio",
        ]
        available_columns = [
            col for col in time_columns if col in df_with_grades.columns
        ]

        for col in available_columns:
            try:
                corr = df_with_grades[col].corr(df_with_grades["avg_grade"])
                if not pd.isna(corr):
                    time_correlations[col] = {
                        "correlation": round(corr, 3),
                        "interpretation": self._interpret_time_correlation(col, corr),
                    }
            except:
                continue

        return time_correlations

    def _analyze_time_patterns(self) -> Dict[str, Any]:
        """Анализ временных паттернов всей группы"""
        time_data = self.data.copy()

        # Распределение по часам
        hourly_counts = time_data["hour"].value_counts().sort_index()
        hourly_percentage = (hourly_counts / len(time_data) * 100).round(2)

        # Распределение по дням недели
        if "day_of_week" in time_data.columns:
            day_order = [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ]
            daily_counts = time_data["day_of_week"].value_counts()
            daily_counts = daily_counts.reindex(day_order, fill_value=0)
            daily_percentage = (daily_counts / len(time_data) * 100).round(2)
        else:
            daily_counts = {}
            daily_percentage = {}

        # Определение пиковых периодов
        peak_hours = hourly_counts.nlargest(3).index.tolist()
        peak_days = (
            daily_counts.nlargest(2).index.tolist() if len(daily_counts) > 0 else []
        )

        # Анализ продолжительности сессий
        session_analysis = self._analyze_learning_sessions(time_data)

        return {
            "hourly_distribution": {
                "counts": hourly_counts.to_dict(),
                "percentages": hourly_percentage.to_dict(),
                "peak_hours": peak_hours,
            },
            "daily_distribution": {
                "counts": daily_counts.to_dict(),
                "percentages": daily_percentage.to_dict(),
                "peak_days": peak_days,
            },
            "weekend_vs_weekday": {
                "weekend_count": (
                    len(time_data[time_data["is_weekend"]])
                    if "is_weekend" in time_data.columns
                    else 0
                ),
                "weekday_count": (
                    len(time_data[~time_data["is_weekend"]])
                    if "is_weekend" in time_data.columns
                    else len(time_data)
                ),
                "weekend_ratio": (
                    len(time_data[time_data["is_weekend"]]) / len(time_data)
                    if "is_weekend" in time_data.columns and len(time_data) > 0
                    else 0
                ),
            },
            "session_analysis": session_analysis,
        }

    def _analyze_learning_sessions(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Анализ учебных сессий"""
        if len(data) < 2:
            return {}

        # Сортируем по времени
        data_sorted = data.sort_values("timestamp")

        # Вычисляем разницу между последовательными событиями
        data_sorted["time_diff"] = (
            data_sorted["timestamp"].diff().dt.total_seconds() / 60
        )  # в минутах

        # Определяем границы сессий (разница > 60 минут)
        data_sorted["new_session"] = data_sorted["time_diff"] > 60
        data_sorted["session_id"] = data_sorted["new_session"].cumsum()

        # Анализируем сессии
        sessions = []
        for session_id, session_data in data_sorted.groupby("session_id"):
            duration = (
                session_data["timestamp"].max() - session_data["timestamp"].min()
            ).total_seconds() / 60
            sessions.append(
                {
                    "session_id": session_id,
                    "duration_minutes": duration,
                    "event_count": len(session_data),
                    "start_time": session_data["timestamp"].min(),
                    "end_time": session_data["timestamp"].max(),
                }
            )

        sessions_df = pd.DataFrame(sessions)

        if len(sessions_df) == 0:
            return {}

        return {
            "total_sessions": len(sessions_df),
            "avg_session_duration": sessions_df["duration_minutes"].mean(),
            "avg_events_per_session": sessions_df["event_count"].mean(),
            "session_duration_distribution": {
                "short (<30min)": len(
                    sessions_df[sessions_df["duration_minutes"] < 30]
                ),
                "medium (30-90min)": len(
                    sessions_df[
                        (sessions_df["duration_minutes"] >= 30)
                        & (sessions_df["duration_minutes"] < 90)
                    ]
                ),
                "long (>=90min)": len(
                    sessions_df[sessions_df["duration_minutes"] >= 90]
                ),
            },
        }

    def _calculate_effectiveness_metrics(self) -> Dict[str, Any]:
        """Расчет метрик эффективности обучения"""
        effectiveness = {"overall": {}, "by_activity_type": {}, "by_time_period": {}}

        # Общие метрики
        total_students = self.data["student_id"].nunique()

        # Метрики по оценкам
        grades_data = self.data.dropna(subset=["grade"])
        if len(grades_data) > 0:
            effectiveness["overall"]["grade_metrics"] = {
                "avg_grade": round(grades_data["grade"].mean(), 2),
                "median_grade": round(grades_data["grade"].median(), 2),
                "grade_std": (
                    round(grades_data["grade"].std(), 2) if len(grades_data) > 1 else 0
                ),
                "grade_range": {
                    "min": int(grades_data["grade"].min()),
                    "max": int(grades_data["grade"].max()),
                },
                "students_with_grades": len(grades_data["student_id"].unique()),
                "percentage_with_grades": round(
                    len(grades_data["student_id"].unique()) / total_students * 100, 1
                ),
            }

        # Эффективность по типам активностей
        if "event_type" in self.data.columns:
            for event_type in self.data["event_type"].unique():
                event_data = self.data[self.data["event_type"] == event_type]
                event_grades = event_data.dropna(subset=["grade"])

                if len(event_grades) > 0:
                    effectiveness["by_activity_type"][event_type] = {
                        "avg_grade": round(event_grades["grade"].mean(), 2),
                        "count_with_grades": len(event_grades),
                        "total_count": len(event_data),
                    }

        # Эффективность по времени
        if "hour" in self.data.columns:
            # Утренние (6-12), дневные (12-18), вечерние (18-24), ночные (0-6)
            time_periods = {
                "morning": (6, 12),
                "afternoon": (12, 18),
                "evening": (18, 24),
                "night": (0, 6),
            }

            for period, (start, end) in time_periods.items():
                if start < end:
                    period_data = self.data[
                        (self.data["hour"] >= start) & (self.data["hour"] < end)
                    ]
                else:  # для ночи (переход через полночь)
                    period_data = self.data[
                        (self.data["hour"] >= start) | (self.data["hour"] < end)
                    ]

                period_grades = period_data.dropna(subset=["grade"])

                if len(period_grades) > 0:
                    effectiveness["by_time_period"][period] = {
                        "avg_grade": round(period_grades["grade"].mean(), 2),
                        "activity_count": len(period_data),
                        "percentage_of_total": round(
                            len(period_data) / len(self.data) * 100, 1
                        ),
                    }

        return effectiveness

    def _identify_learning_clusters(self) -> Dict[str, Any]:
        """Идентификация кластеров студентов по стилю обучения"""
        # Создаем матрицу признаков для кластеризации
        features_data = []

        for student_id, profile in self.student_profiles.items():
            features = {
                "student_id": student_id,
                "total_activities": profile["basic_metrics"]["total_events"],
                "events_per_day": profile["basic_metrics"]["events_per_day"],
                "consistency": profile["engagement_metrics"]["consistency_score"],
                "balance_score": profile["engagement_metrics"][
                    "activity_balance_score"
                ],
                "weekend_ratio": profile["time_patterns"]["weekend_ratio"],
            }

            # Добавляем соотношения активностей
            activity_balance = profile.get("activity_balance", {})
            for activity in ["video_watch", "reading", "quiz_attempt", "forum_post"]:
                features[f"{activity}_ratio"] = activity_balance.get(activity, 0)

            # Добавляем оценки, если есть
            if profile["performance_metrics"]["avg_grade"] is not None:
                features["avg_grade"] = profile["performance_metrics"]["avg_grade"]

            features_data.append(features)

        if len(features_data) < 3:
            return {"error": "Недостаточно данных для кластеризации"}

        features_df = pd.DataFrame(features_data)

        # Выбираем числовые признаки для кластеризации
        numeric_columns = [
            "total_activities",
            "events_per_day",
            "consistency",
            "balance_score",
            "weekend_ratio",
            "video_watch_ratio",
            "reading_ratio",
            "quiz_attempt_ratio",
            "forum_post_ratio",
        ]

        # Проверяем, какие признаки доступны
        available_columns = [
            col for col in numeric_columns if col in features_df.columns
        ]

        if len(available_columns) < 2:
            return {"error": "Недостаточно признаков для кластеризации"}

        # Подготавливаем данные
        X = features_df[available_columns].fillna(0)

        # Стандартизируем
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Определяем оптимальное количество кластеров (метод локтя)
        inertia = []
        k_range = range(2, min(6, len(X_scaled)))

        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X_scaled)
            inertia.append(kmeans.inertia_)

        # Используем 3 кластера (или меньше если данных мало)
        n_clusters = min(3, len(X_scaled))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        features_df["cluster"] = kmeans.fit_predict(X_scaled)

        # Анализируем кластеры
        clusters_summary = {}
        for cluster_id in range(n_clusters):
            cluster_data = features_df[features_df["cluster"] == cluster_id]

            # Характеристики кластера
            cluster_summary = {
                "size": len(cluster_data),
                "student_ids": cluster_data["student_id"].tolist(),
                "characteristics": {},
            }

            # Средние значения по признакам
            for col in available_columns:
                cluster_summary["characteristics"][col] = {
                    "mean": round(cluster_data[col].mean(), 3),
                    "std": (
                        round(cluster_data[col].std(), 3)
                        if len(cluster_data) > 1
                        else 0
                    ),
                }

            # Описание кластера
            cluster_summary["description"] = self._describe_cluster(
                cluster_summary["characteristics"]
            )

            clusters_summary[f"cluster_{cluster_id}"] = cluster_summary

        return {
            "clusters": clusters_summary,
            "cluster_centers": kmeans.cluster_centers_.tolist(),
            "feature_names": available_columns,
            "total_students_clustered": len(features_df),
        }

    def _compare_weekday_weekend(self) -> Dict[str, Any]:
        """Сравнение активности в будни и выходные"""
        if "is_weekend" not in self.data.columns:
            return {"error": "Данные о выходных отсутствуют"}

        weekday_data = self.data[~self.data["is_weekend"]]
        weekend_data = self.data[self.data["is_weekend"]]

        comparison = {
            "weekday": {
                "total_events": len(weekday_data),
                "unique_students": weekday_data["student_id"].nunique(),
                "events_per_student": (
                    len(weekday_data) / weekday_data["student_id"].nunique()
                    if len(weekday_data) > 0
                    else 0
                ),
                "avg_duration": (
                    weekday_data["duration_minutes"].mean()
                    if "duration_minutes" in weekday_data.columns
                    else None
                ),
            },
            "weekend": {
                "total_events": len(weekend_data),
                "unique_students": weekend_data["student_id"].nunique(),
                "events_per_student": (
                    len(weekend_data) / weekend_data["student_id"].nunique()
                    if len(weekend_data) > 0
                    else 0
                ),
                "avg_duration": (
                    weekend_data["duration_minutes"].mean()
                    if "duration_minutes" in weekend_data.columns
                    else None
                ),
            },
        }

        # Сравнение оценок
        weekday_grades = weekday_data.dropna(subset=["grade"])
        weekend_grades = weekend_data.dropna(subset=["grade"])

        if len(weekday_grades) > 0:
            comparison["weekday"]["grade_metrics"] = {
                "avg_grade": weekday_grades["grade"].mean(),
                "count": len(weekday_grades),
            }

        if len(weekend_grades) > 0:
            comparison["weekend"]["grade_metrics"] = {
                "avg_grade": weekend_grades["grade"].mean(),
                "count": len(weekend_grades),
            }

        # Различия в типах активностей
        if len(weekday_data) > 0 and len(weekend_data) > 0:
            weekday_activities = (
                weekday_data["event_type"].value_counts(normalize=True).to_dict()
            )
            weekend_activities = (
                weekend_data["event_type"].value_counts(normalize=True).to_dict()
            )

            comparison["activity_differences"] = {}
            all_activities = set(
                list(weekday_activities.keys()) + list(weekend_activities.keys())
            )

            for activity in all_activities:
                weekday_pct = weekday_activities.get(activity, 0)
                weekend_pct = weekend_activities.get(activity, 0)
                difference = weekend_pct - weekday_pct

                if abs(difference) > 0.05:  # Значимые различия (>5%)
                    comparison["activity_differences"][activity] = {
                        "weekday_percentage": round(weekday_pct * 100, 1),
                        "weekend_percentage": round(weekend_pct * 100, 1),
                        "difference_percentage": round(difference * 100, 1),
                    }

        return comparison

    def _predict_performance_factors(self) -> Dict[str, Any]:
        """Анализ факторов, влияющих на успеваемость"""
        # Создаем датафрейм с потенциальными предикторами
        predictors_data = []

        for student_id, student_data in self.data.groupby("student_id"):
            row = {"student_id": student_id}

            # Количество активностей по типам
            for event_type in [
                "video_watch",
                "reading",
                "quiz_attempt",
                "forum_post",
                "assignment_submit",
            ]:
                row[f"count_{event_type}"] = len(
                    student_data[student_data["event_type"] == event_type]
                )

            # Общие метрики
            row["total_activities"] = len(student_data)
            row["unique_days"] = student_data["date"].nunique()
            row["events_per_day"] = (
                row["total_activities"] / row["unique_days"]
                if row["unique_days"] > 0
                else 0
            )

            # Временные метрики
            if "hour" in student_data.columns:
                row["avg_hour"] = student_data["hour"].mean()
                row["hour_std"] = (
                    student_data["hour"].std() if len(student_data) > 1 else 0
                )

            # Длительность
            duration_data = student_data.dropna(subset=["duration_minutes"])
            row["total_duration"] = duration_data["duration_minutes"].sum()
            row["avg_duration"] = (
                duration_data["duration_minutes"].mean()
                if len(duration_data) > 0
                else 0
            )

            # Оценка
            grades_data = student_data.dropna(subset=["grade"])
            if len(grades_data) > 0:
                row["grade"] = grades_data["grade"].mean()

            predictors_data.append(row)

        df_predictors = pd.DataFrame(predictors_data)

        if "grade" not in df_predictors.columns or df_predictors["grade"].isna().all():
            return {"error": "Недостаточно данных об оценках"}

        # Убираем студентов без оценок
        df_with_grades = df_predictors.dropna(subset=["grade"])

        if len(df_with_grades) < 3:
            return {"error": "Недостаточно данных для анализа"}

        # Вычисляем корреляции с оценкой
        correlations = {}
        predictor_columns = [
            col
            for col in df_with_grades.columns
            if col not in ["student_id", "grade"] and df_with_grades[col].nunique() > 1
        ]

        for col in predictor_columns:
            try:
                corr = df_with_grades[col].corr(df_with_grades["grade"])
                if not pd.isna(corr):
                    correlations[col] = {
                        "correlation": round(corr, 3),
                        "abs_correlation": abs(round(corr, 3)),
                        "interpretation": self._interpret_correlation(col, corr),
                    }
            except:
                continue

        # Сортируем по абсолютному значению корреляции
        sorted_correlations = sorted(
            correlations.items(), key=lambda x: x[1]["abs_correlation"], reverse=True
        )

        # Топ-5 факторов
        top_factors = {k: v for k, v in sorted_correlations[:5]}

        # Простая линейная регрессия для определения весов
        try:
            from sklearn.linear_model import LinearRegression

            # Выбираем топ-3 предиктора
            top_predictors = list(top_factors.keys())[:3]
            X = df_with_grades[top_predictors].fillna(0)
            y = df_with_grades["grade"]

            # Стандартизируем
            X_scaled = (X - X.mean()) / X.std()

            model = LinearRegression()
            model.fit(X_scaled, y)

            # Коэффициенты
            coefficients = dict(zip(top_predictors, model.coef_))

            prediction_factors = {
                "top_factors": top_factors,
                "regression_coefficients": coefficients,
                "r_squared": round(model.score(X_scaled, y), 3),
                "intercept": round(model.intercept_, 2),
            }

        except Exception as e:
            logger.warning(f"Не удалось выполнить регрессионный анализ: {e}")
            prediction_factors = {
                "top_factors": top_factors,
                "regression_coefficients": None,
                "error": "Не удалось выполнить регрессионный анализ",
            }

        return prediction_factors

    # Вспомогательные методы

    def _calculate_real_consistency(self, student_data: pd.DataFrame) -> float:
        """Расчет реальной консистентности обучения"""
        if "date" not in student_data.columns or len(student_data) < 2:
            return 0

        unique_dates = sorted(student_data["date"].unique())
        n_days = len(unique_dates)

        if n_days < 2:
            return 0

        # Интервалы между днями с активностью
        intervals = []
        for i in range(1, n_days):
            interval = (unique_dates[i] - unique_dates[i - 1]).days
            intervals.append(interval)

        # Коэффициент вариации интервалов (чем меньше, тем консистентнее)
        if len(intervals) > 1 and np.mean(intervals) > 0:
            cv = np.std(intervals) / np.mean(intervals)
            consistency = 1 / (1 + cv)  # Преобразуем в шкалу 0-1
            return round(min(1, max(0, consistency)), 3)

        return 0

    def _identify_preferred_time_span(self, student_data: pd.DataFrame) -> str:
        """Определение предпочитаемого времени обучения"""
        if "hour" not in student_data.columns:
            return "unknown"

        hour_counts = student_data["hour"].value_counts()
        if len(hour_counts) == 0:
            return "unknown"

        avg_hour = hour_counts.idxmax()

        if 5 <= avg_hour < 12:
            return "morning"
        elif 12 <= avg_hour < 17:
            return "afternoon"
        elif 17 <= avg_hour < 22:
            return "evening"
        else:
            return "night"

    def _calculate_activity_balance(
        self, student_data: pd.DataFrame
    ) -> Dict[str, float]:
        """Расчет баланса активностей"""
        if "event_type" not in student_data.columns or len(student_data) == 0:
            return {}

        event_counts = student_data["event_type"].value_counts()
        total = event_counts.sum()

        balance = {event: count / total for event, count in event_counts.items()}
        return balance

    def _calculate_balance_score(self, activity_balance: Dict[str, float]) -> float:
        """Оценка сбалансированности активностей (энтропия)"""
        if not activity_balance:
            return 0

        # Энтропия Шеннона (чем больше, тем более сбалансированы активности)
        from math import log

        entropy = 0
        for prob in activity_balance.values():
            if prob > 0:
                entropy -= prob * log(prob)

        # Нормализуем к шкале 0-1
        max_entropy = log(len(activity_balance))
        if max_entropy > 0:
            return round(entropy / max_entropy, 3)

        return 0

    def _calculate_significance(self, correlation: float, n: int) -> str:
        """Определение статистической значимости корреляции"""
        if n < 3:
            return "недостаточно данных"

        # Упрощенная проверка значимости
        abs_corr = abs(correlation)

        if abs_corr < 0.1:
            return "очень слабая"
        elif abs_corr < 0.3:
            return "слабая"
        elif abs_corr < 0.5:
            return "умеренная"
        elif abs_corr < 0.7:
            return "сильная"
        else:
            return "очень сильная"

    def _interpret_correlation(self, factor: str, correlation: float) -> str:
        """Интерпретация корреляции"""
        abs_corr = abs(correlation)

        if "duration" in factor or "total_" in factor:
            direction = "положительная" if correlation > 0 else "отрицательная"
            strength = self._calculate_significance(
                correlation, 10
            )  # n здесь не используется

            if "duration" in factor:
                if correlation > 0:
                    return f"{strength} {direction} связь: больше времени → выше оценки"
                else:
                    return f"{strength} {direction} связь: больше времени → ниже оценки"
            else:
                if correlation > 0:
                    return f"{strength} {direction} связь: больше активностей → выше оценки"
                else:
                    return f"{strength} {direction} связь: больше активностей → ниже оценки"

        elif "count_" in factor:
            activity = factor.replace("count_", "")
            if correlation > 0:
                return f"Увеличение активности '{activity}' связано с повышением оценок"
            else:
                return f"Увеличение активности '{activity}' связано со снижением оценок"

        return f"Корреляция: {round(correlation, 3)}"

    def _interpret_time_correlation(self, factor: str, correlation: float) -> str:
        """Интерпретация временной корреляции"""
        abs_corr = abs(correlation)

        if factor == "avg_hour":
            if correlation > 0:
                return "Более позднее время обучения связано с более высокими оценками"
            else:
                return "Более раннее время обучения связано с более высокими оценками"

        elif "ratio" in factor:
            time_period = factor.replace("_ratio", "")
            if correlation > 0:
                return f"Больше активности в {time_period} связано с более высокими оценками"
            else:
                return f"Больше активности в {time_period} связано с более низкими оценками"

        return f"Временная корреляция: {round(correlation, 3)}"

    def _describe_cluster(self, characteristics: Dict[str, Any]) -> str:
        """Описание кластера на основе характеристик"""
        descriptors = []

        # Анализируем активность
        if "total_activities" in characteristics:
            mean_activities = characteristics["total_activities"]["mean"]
            if mean_activities > 100:
                descriptors.append("высокая активность")
            elif mean_activities > 50:
                descriptors.append("средняя активность")
            else:
                descriptors.append("низкая активность")

        # Анализируем консистентность
        if "consistency" in characteristics:
            mean_consistency = characteristics["consistency"]["mean"]
            if mean_consistency > 0.7:
                descriptors.append("регулярное обучение")
            elif mean_consistency > 0.4:
                descriptors.append("нерегулярное обучение")
            else:
                descriptors.append("случайное обучение")

        # Анализируем баланс
        if "balance_score" in characteristics:
            mean_balance = characteristics["balance_score"]["mean"]
            if mean_balance > 0.7:
                descriptors.append("сбалансированный стиль")
            elif mean_balance > 0.4:
                descriptors.append("умеренно сбалансированный")
            else:
                descriptors.append("специализированный стиль")

        # Анализируем предпочтения по времени
        if "weekend_ratio" in characteristics:
            weekend_ratio = characteristics["weekend_ratio"]["mean"]
            if weekend_ratio > 0.3:
                descriptors.append("предпочитает выходные")
            else:
                descriptors.append("предпочитает будни")

        if not descriptors:
            return "Не удалось определить характеристики кластера"

        return ", ".join(descriptors).capitalize()

    def generate_recommendations(self) -> Dict[str, List[str]]:
        """Генерация персонализированных рекомендаций на основе реального анализа"""
        recommendations = {}

        for student_id, profile in self.student_profiles.items():
            student_recs = []

            # 1. Рекомендации по консистентности
            consistency = profile["engagement_metrics"]["consistency_score"]
            if consistency < 0.5:
                student_recs.append(
                    "📅 Улучшите регулярность занятий. Старайтесь заниматься каждый день или через день."
                )

            # 2. Рекомендации по балансу активностей
            activity_balance = profile.get("activity_balance", {})
            if activity_balance:
                # Находим самую частую и самую редкую активность
                if len(activity_balance) >= 2:
                    most_common = max(activity_balance, key=activity_balance.get)
                    least_common = min(activity_balance, key=activity_balance.get)

                    if (
                        activity_balance[most_common] > 0.5
                    ):  # Если одна активность > 50%
                        student_recs.append(
                            f"⚖️ Диверсифицируйте активности. Сейчас преобладает: {most_common}. Попробуйте больше {least_common}."
                        )

            # 3. Рекомендации по времени
            time_patterns = profile["time_patterns"]
            preferred_time = time_patterns.get("preferred_time", "")
            weekend_ratio = time_patterns.get("weekend_ratio", 0)

            if preferred_time in ["night", "late_night"]:
                student_recs.append(
                    "⏰ Рассмотрите перенос занятий на дневное время для лучшего усвоения материала."
                )

            if weekend_ratio > 0.7:
                student_recs.append(
                    "🏖️ Вы учитесь в основном по выходным. Попробуйте распределить нагрузку на неделю."
                )
            elif weekend_ratio < 0.1:
                student_recs.append(
                    "💼 Вы учитесь только в будни. Выходные могут быть хорошим временем для закрепления материала."
                )

            # 4. Рекомендации на основе кластеризации (если есть)
            if hasattr(self, "clustering_results"):
                # Здесь можно добавить рекомендации на основе кластера
                pass

            # 5. Рекомендации на основе успеваемости
            performance = profile["performance_metrics"]
            if performance["avg_grade"] is not None:
                avg_grade = performance["avg_grade"]
                if avg_grade < 70:
                    student_recs.append(
                        "📈 У вас низкие оценки. Рекомендуется увеличить время на подготовку и чаще проходить тесты."
                    )
                elif avg_grade < 85:
                    student_recs.append(
                        "📊 Ваши оценки средние. Сфокусируйтесь на слабых местах и задавайте вопросы на форуме."
                    )
                else:
                    student_recs.append(
                        "🎉 Отличные оценки! Продолжайте в том же духе, можно помочь другим студентам на форуме."
                    )

            # 6. Рекомендации на основе корреляций (если есть)
            if hasattr(self, "correlation_analysis"):
                # Можно добавить рекомендации на основе факторов успеха
                pass

            # Добавляем общие рекомендации если мало специфических
            if len(student_recs) < 3:
                student_recs.extend(
                    [
                        "📚 Делайте короткие перерывы во время учебы (метод Помодоро)",
                        "🔁 Повторяйте материал через день для лучшего запоминания",
                        "❓ Задавайте вопросы на форуме, если что-то непонятно",
                    ]
                )

            recommendations[student_id] = student_recs[
                :5
            ]  # Ограничиваем 5 рекомендациями

        return recommendations


if __name__ == "__main__":
    # Пример использования
    import sys

    sys.path.append(".")

    from parser import LMSLogParser

    # Загрузка данных
    parser = LMSLogParser("data/sample_logs.csv")
    data = parser.parse()

    # Анализ
    analyzer = LearningPathAnalyzer(data)
    results = analyzer.analyze_learning_patterns()

    print("Реальный анализ завершен!")
    print(f"Проанализировано студентов: {len(results['student_profiles'])}")

    # Пример вывода корреляций
    corr_analysis = results["correlation_analysis"]
    if "ranked_factors" in corr_analysis:
        print("\nТоп-5 факторов успеваемости:")
        for i, factor in enumerate(corr_analysis["ranked_factors"], 1):
            print(f"{i}. {factor['factor']}: корреляция = {factor['correlation']}")

    # Генерация рекомендаций
    recommendations = analyzer.generate_recommendations()
    print(
        f"\nСгенерировано рекомендаций: {sum(len(r) for r in recommendations.values())}"
    )

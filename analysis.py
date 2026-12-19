#!/usr/bin/env python3
"""Воспроизводимый анализ выгрузки Telegram-канала.

Запуск: python analysis.py
Вход: messages.csv рядом со скриптом (UTF-8 BOM, разделитель «;»).
Выход: три CSV, quality.json и пять PNG в той же папке.

Исходник, README.md и requirements.txt скрипт не изменяет.
Группы сообщений — оценочные публикации, а не достоверные album_id.
Просмотры — накопленные счётчики; они не означают уникальных людей.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from textwrap import shorten

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "messages.csv"
TZ = "Europe/Moscow"
WINDOW_SECONDS = 1
NAVY = "#193653"
TEAL = "#168F92"
ORANGE = "#E58D39"
LIGHT_TEAL = "#D9EFEF"
GREY = "#C7D3DE"
TEXT = "#213447"
MUTED = "#637789"
GRID = "#E4EBF1"
PAPER = "#FBFCFE"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.facecolor": PAPER,
    "figure.facecolor": PAPER,
    "savefig.facecolor": PAPER,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": False,
    "axes.unicode_minus": False,
})

MONTH_NAMES = ["янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен", "окт", "ноя", "дек"]
SHORT_TITLES = {
    1741: "Встреча выпускников",
    1938: "Принятие Присяги",
    1950: "Учебно-воспитательный сбор",
    2097: "Серебро Европы по боксу",
    1766: "Вручение офицерских погон",
    2089: "День сотрудника ОВД",
    2406: "День защитника Отечества",
    2067: "День народного единства",
    2451: "8 Марта",
    1951: "Первая полицейская миля",
    434: "Анонс сбора «Наследники Победы»",
    1121: "Материалы конкурса «Великая Победа»",
    618: "Фото и видео участников",
    2237: "Истории студенческой жизни",
    1872: "50-летие высшей школы милиции",
    837: "Утренняя зарядка участников сбора",
}


def number(value: float | int, decimals: int = 0) -> str:
    text = f"{value:,.{decimals}f}".replace(",", " ")
    return text.replace(".", ",")


def percentage(value: float, decimals: int = 1) -> str:
    return number(value, decimals) + "%"


def read_source() -> pd.DataFrame:
    df = pd.read_csv(SOURCE, sep=";", encoding="utf-8-sig")
    required = {"date", "message_id", "channel_id", "message", "views", "comments", "reactions", "reactions_total", "forwards", "forwarded", "channel_url"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"В исходнике отсутствуют столбцы: {sorted(missing)}")
    if df.duplicated(["channel_id", "message_id"]).any():
        raise ValueError("Повторяются пары channel_id + message_id; требуется проверка исходника.")
    for column in ("message_id", "channel_id", "views", "reactions_total", "forwards", "forwarded"):
        df[column] = pd.to_numeric(df[column], errors="raise")
        if df[column].isna().any():
            raise ValueError(f"В обязательном столбце {column} есть пропуски.")
    if (df[["views", "reactions_total", "forwards"]] < 0).any().any():
        raise ValueError("В счётчиках есть отрицательные значения.")
    df["comments"] = pd.to_numeric(df["comments"], errors="raise")
    df["published_at_utc"] = pd.to_datetime(df["date"], utc=True, errors="raise")
    df["is_media_placeholder"] = df["message"].eq("MediaMessage")
    return df.sort_values(["channel_id", "message_id"]).reset_index(drop=True)


def group_indices(df: pd.DataFrame, window_seconds: int) -> tuple[list[np.ndarray], dict]:
    """Соседние ID и неотрицательный временной интервал в пределах порога.

    Несколько самостоятельных текстовых сообщений без media сохраняются
    отдельно даже при одинаковом timestamp. Неоднозначные смешанные группы
    с несколькими текстами останавливают анализ, чтобы не скрыть ошибку.
    """
    gap = df["published_at_utc"].diff().dt.total_seconds()
    boundary = (
        df["channel_id"].ne(df["channel_id"].shift())
        | df["message_id"].diff().ne(1)
        | gap.lt(0)
        | gap.gt(window_seconds)
    )
    raw_groups = list(df.groupby(boundary.cumsum(), sort=False).indices.values())
    groups: list[np.ndarray] = []
    separated_ids = []
    for indices in raw_groups:
        chunk = df.iloc[indices]
        text_count = int((~chunk["is_media_placeholder"]).sum())
        media_count = int(chunk["is_media_placeholder"].sum())
        if text_count > 1 and media_count:
            raise ValueError(
                "Неоднозначная группа: несколько текстов и media; "
                f"проверьте ID {chunk['message_id'].tolist()}."
            )
        if text_count > 1:
            separated_ids.append(chunk["message_id"].astype(int).tolist())
            groups.extend(np.array([idx], dtype=int) for idx in indices)
        else:
            groups.append(indices)
    return groups, {
        "window_seconds": window_seconds,
        "before_text_split": len(raw_groups),
        "after_text_split": len(groups),
        "separated_text_message_ids": separated_ids,
        "groups_without_caption": sum(int(df.iloc[idx]["is_media_placeholder"].all()) for idx in groups),
    }


def reconstruct(df: pd.DataFrame) -> pd.DataFrame:
    groups, _ = group_indices(df, WINDOW_SECONDS)
    rows = []
    for indices in groups:
        chunk = df.iloc[indices]
        captions = chunk.loc[~chunk["is_media_placeholder"]]
        caption = captions.iloc[0] if len(captions) else None
        anchor = caption if caption is not None else chunk.iloc[0]
        max_view_row = chunk.loc[chunk["views"].idxmax()]
        reaction_rows = chunk.loc[chunk["reactions_total"].gt(0)]
        comments = chunk["comments"].max() if chunk["comments"].notna().any() else np.nan
        if len(reaction_rows) > 1:
            raise ValueError(f"У группы {chunk['message_id'].tolist()} несколько строк с реакциями.")
        reaction_holder = reaction_rows.iloc[0] if len(reaction_rows) else None
        timestamp = chunk["published_at_utc"].min()
        views = int(chunk["views"].max())
        reactions = int(chunk["reactions_total"].max())
        forwards = int(chunk["forwards"].max())
        caption_id = int(caption["message_id"]) if caption is not None else None
        anchor_id = int(anchor["message_id"])
        row = {
            "publication_id": f"{int(anchor['channel_id'])}:{anchor_id}",
            "channel_id": int(anchor["channel_id"]),
            "anchor_message_id": anchor_id,
            "caption_message_id": caption_id,
            "first_message_id": int(chunk["message_id"].min()),
            "last_message_id": int(chunk["message_id"].max()),
            "source_message_ids": json.dumps(chunk["message_id"].astype(int).tolist(), separators=(",", ":")),
            "component_count": len(chunk),
            "text_component_count": len(captions),
            "media_placeholder_count": int(chunk["is_media_placeholder"].sum()),
            "published_at_utc": timestamp,
            "published_at_moscow": timestamp.tz_convert(TZ),
            "publication_url": f"{str(anchor['channel_url']).rstrip('/')}/{anchor_id}",
            "text": str(caption["message"]) if caption is not None else "",
            "views": views,
            "max_views_message_id": int(max_view_row["message_id"]),
            "reactions_total": reactions,
            "positive_reaction_component_count": len(reaction_rows),
            "reaction_holder_message_id": int(reaction_holder["message_id"]) if reaction_holder is not None else None,
            "reaction_holder_views": int(reaction_holder["views"]) if reaction_holder is not None else np.nan,
            "forwards": forwards,
            "comments": comments,
            "comments_known": bool(chunk["comments"].notna().any()),
            "forwarded": int(chunk["forwarded"].max()),
            "reactions_per_100_views": reactions / views * 100 if views else np.nan,
            "forwards_per_100_views": forwards / views * 100 if views else np.nan,
        }
        rows.append(row)
    result = pd.DataFrame(rows).sort_values(["published_at_utc", "anchor_message_id"]).reset_index(drop=True)
    for column in ("caption_message_id", "reaction_holder_message_id", "reaction_holder_views", "comments"):
        result[column] = result[column].astype("Int64")
    result["month"] = result["published_at_moscow"].dt.strftime("%Y-%m")
    result["date_moscow"] = result["published_at_moscow"].dt.strftime("%Y-%m-%d")
    return result


def make_summaries(posts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    monthly = posts.groupby("month", sort=True).agg(
        publications=("publication_id", "size"),
        views_median=("views", "median"),
        views_q25=("views", lambda x: x.quantile(.25)),
        views_q75=("views", lambda x: x.quantile(.75)),
        views_mean=("views", "mean"),
        max_views_sum=("views", "sum"),
        reactions_sum=("reactions_total", "sum"),
        reactions_median=("reactions_total", "median"),
        reactions_per_100_views_median=("reactions_per_100_views", "median"),
        forwards_sum=("forwards", "sum"),
        forwards_median=("forwards", "median"),
        comments_known=("comments", "count"),
        comments_positive=("comments", lambda x: int(x.gt(0).sum())),
        comments_sum=("comments", lambda x: x.sum(min_count=1)),
    ).reset_index()
    first = posts["published_at_moscow"].min()
    last = posts["published_at_moscow"].max()
    incomplete = set()
    if first.day != 1:
        incomplete.add(first.strftime("%Y-%m"))
    if last.day != last.days_in_month:
        incomplete.add(last.strftime("%Y-%m"))
    monthly["partial_boundary_month"] = monthly["month"].isin(incomplete)
    daily = posts.groupby("date_moscow", sort=True).agg(
        publications=("publication_id", "size"),
        max_views_sum=("views", "sum"),
        reactions_sum=("reactions_total", "sum"),
        forwards_sum=("forwards", "sum"),
    )
    calendar = pd.date_range(first.date(), last.date(), freq="D").strftime("%Y-%m-%d")
    daily = daily.reindex(calendar, fill_value=0).rename_axis("date_moscow").reset_index()
    return monthly, daily


def numeric_summary(series: pd.Series, include_sum: bool = True) -> dict:
    valid = series.dropna().astype(float)
    result = {
        "known_count": int(len(valid)),
        "missing_count": int(series.isna().sum()),
        "mean": float(valid.mean()),
        "median": float(valid.median()),
        "q25": float(valid.quantile(.25)),
        "q75": float(valid.quantile(.75)),
        "min": float(valid.min()),
        "max": float(valid.max()),
    }
    if include_sum:
        result["sum"] = float(valid.sum())
    return result


def build_quality(raw: pd.DataFrame, posts: pd.DataFrame, monthly: pd.DataFrame) -> dict:
    dictionaries = []
    for item in raw["reactions"]:
        parsed = ast.literal_eval(item) if pd.notna(item) else {}
        if not isinstance(parsed, dict):
            raise ValueError("Поле reactions должно содержать словарь или пропуск.")
        dictionaries.append(sum(parsed.values()))
    dictionary_mismatches = int(np.sum(np.asarray(dictionaries) != raw["reactions_total"].to_numpy()))
    if dictionary_mismatches:
        raise ValueError(f"В {dictionary_mismatches} строках словарь реакций расходится с reactions_total.")
    source_columns = [c for c in raw.columns if c not in {"published_at_utc", "is_media_placeholder"}]
    known_comments = int(posts["comments"].count())
    no_comments = int(posts["comments"].eq(0).sum())
    gaps = raw.groupby("channel_id")["message_id"].diff().fillna(1)
    return {
        "source": {
            "filename": SOURCE.name,
            "sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            "bytes": SOURCE.stat().st_size,
            "encoding": "utf-8-sig",
            "delimiter": ";",
            "rows": len(raw),
            "columns": len(source_columns),
            "column_names": source_columns,
            "missing_values": {c: int(raw[c].isna().sum()) for c in source_columns},
            "duplicate_channel_message_ids": int(raw.duplicated(["channel_id", "message_id"]).sum()),
            "id_gap_runs": int(gaps.gt(1).sum()),
            "unobserved_ids_between_min_max": int((gaps - 1).clip(lower=0).sum()),
            "media_placeholder_rows": int(raw["is_media_placeholder"].sum()),
            "text_rows": int((~raw["is_media_placeholder"]).sum()),
            "unique_texts": int(raw.loc[~raw["is_media_placeholder"], "message"].nunique()),
            "channel_members_count_values": sorted(int(x) for x in raw["channel_members_count"].dropna().unique()),
            "export_timestamp": None,
        },
        "dates": {
            "source_timezone": "UTC",
            "analysis_timezone": TZ,
            "first_utc": posts["published_at_utc"].min().isoformat(),
            "last_utc": posts["published_at_utc"].max().isoformat(),
            "first_moscow": posts["published_at_moscow"].min().isoformat(),
            "last_moscow": posts["published_at_moscow"].max().isoformat(),
            "calendar_days_inclusive": int((posts["published_at_moscow"].max().date() - posts["published_at_moscow"].min().date()).days + 1),
            "days_with_observed_publications": int(posts["date_moscow"].nunique()),
            "partial_boundary_months": monthly.loc[monthly["partial_boundary_month"], "month"].tolist(),
        },
        "reconstruction": {
            "method": "Same channel, consecutive message IDs, nonnegative adjacent time gap <= 1 second; text-only groups with multiple texts split into separate records.",
            "window_seconds": WINDOW_SECONDS,
            "publication_count": len(posts),
            "multiple_component_groups": int(posts["component_count"].gt(1).sum()),
            "single_component_groups": int(posts["component_count"].eq(1).sum()),
            "groups_without_caption": posts.loc[posts["caption_message_id"].isna(), "source_message_ids"].map(json.loads).tolist(),
            "max_component_count": int(posts["component_count"].max()),
            "component_count_histogram": {str(k): int(v) for k, v in posts["component_count"].value_counts().sort_index().items()},
            "positive_reaction_components_histogram": {str(k): int(v) for k, v in posts["positive_reaction_component_count"].value_counts().sort_index().items()},
            "sensitivity": [group_indices(raw, seconds)[1] for seconds in (0, 1, 2, 5)],
            "ambiguous_mixed_text_media_groups": 0,
            "all_source_rows_accounted_for": bool(int(posts["component_count"].sum()) == len(raw)),
            "metric_aggregation": "max per reconstructed publication; comments remain unknown when all component comments are missing",
        },
        "checks": {
            "reaction_dictionary_mismatches": dictionary_mismatches,
            "raw_reactions_sum": int(raw["reactions_total"].sum()),
            "publication_reactions_sum": int(posts["reactions_total"].sum()),
            "reaction_sum_preserved": bool(raw["reactions_total"].sum() == posts["reactions_total"].sum()),
            "raw_views_sum": int(raw["views"].sum()),
            "publication_max_views_sum": int(posts["views"].sum()),
            "raw_to_grouped_views_sum_ratio": float(raw["views"].sum() / posts["views"].sum()),
            "raw_rows_to_publications_ratio": float(len(raw) / len(posts)),
            "max_views_median": float(posts["views"].median()),
            "reaction_holder_views_median": float(posts["reaction_holder_views"].median()),
            "max_vs_reaction_holder_median_difference_percent": float((posts["views"].median() / posts["reaction_holder_views"].median() - 1) * 100),
        },
        "metrics": {
            **{name: numeric_summary(posts[name], include_sum=not name.endswith("_per_100_views")) for name in ("views", "reactions_total", "forwards", "comments", "reactions_per_100_views", "forwards_per_100_views")},
            "weighted_reactions_per_100_views": float(posts["reactions_total"].sum() / posts["views"].sum() * 100),
            "comments_known_publications": known_comments,
            "comments_missing_publications": int(posts["comments"].isna().sum()),
            "comments_zero_publications": no_comments,
            "comments_positive_publications": int(posts["comments"].gt(0).sum()),
            "zero_comments_percent_among_known": no_comments / known_comments * 100,
            "incoming_forwarded_publications": int(posts["forwarded"].gt(0).sum()),
        },
        "limitations": [
            "No album ID: reconstructed publications are an explicit heuristic, not verified original post objects.",
            "Views are cumulative counters, not unique reach; summing posts does not deduplicate people.",
            "The export timestamp and fixed-age metrics are unavailable; months contain posts of different ages.",
            "The subscriber field is constant; it cannot establish historical subscriber growth.",
            "Missing comments are not zeros; content and calendar comparisons are observational, not causal.",
            "Gaps in message IDs and boundary months prevent a claim that the export is complete.",
        ],
        "software": {"pandas": pd.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__},
    }


def style_axis(ax, horizontal: bool = False) -> None:
    ax.set_axisbelow(True)
    ax.grid(axis="x" if horizontal else "y", color=GRID, linewidth=.8)
    ax.tick_params(axis="both", length=0, pad=8)
    axis = ax.xaxis if horizontal else ax.yaxis
    axis.set_major_formatter(FuncFormatter(lambda value, _: number(value)))


def header(fig, title: str, subtitle: str) -> None:
    fig.text(.055, .955, title, fontsize=22, weight="bold", ha="left", va="top", color=NAVY)
    fig.text(.055, .903, subtitle, fontsize=12.5, ha="left", va="top", color=MUTED)


def footer(fig, extra: str = "", y: float = .055) -> None:
    fig.text(.055, y, "Источник: messages.csv · 411 восстановленных публикаций · время: Москва", fontsize=9.5, color=MUTED)
    fig.text(.055, y - .021, extra or "Метод: соседние ID и интервал ≤ 1 с; метрики — максимум по группе. Группы являются оценочными.", fontsize=9.2, color=MUTED)


def save(fig, filename: str) -> None:
    fig.savefig(ROOT / filename, dpi=190)
    plt.close(fig)


def month_labels(monthly: pd.DataFrame, counts: bool = False) -> list[str]:
    labels = []
    for row in monthly.itertuples():
        year, month = row.month.split("-")
        text = f"{MONTH_NAMES[int(month)-1]} {year[2:]}" + ("*" if row.partial_boundary_month else "")
        if counts:
            text += f"\nn={row.publications}"
        labels.append(text)
    return labels


def figure_activity(posts: pd.DataFrame, monthly: pd.DataFrame, daily: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(16, 10))
    may = monthly.loc[monthly["month"].eq("2025-05")].iloc[0]
    header(fig, "Треть публикаций пришлась на май 2025 года", f"{int(may.publications)} из {len(posts)} публикаций — {percentage(may.publications / len(posts) * 100)}. Всплеск активности выделяется на фоне остальных месяцев.")
    ax = fig.add_axes([.065, .47, .89, .36])
    x = np.arange(len(monthly))
    colors = [ORANGE if month == "2025-05" else NAVY for month in monthly["month"]]
    bars = ax.bar(x, monthly["publications"], width=.63, color=colors)
    for bar, partial in zip(bars, monthly["partial_boundary_month"]):
        if partial:
            bar.set_facecolor(GREY)
            bar.set_hatch("///")
            bar.set_edgecolor(MUTED)
            bar.set_linewidth(.4)
    ax.set_ylim(0, monthly["publications"].max() * 1.18)
    ax.set_xticks(x, month_labels(monthly), fontsize=10.4)
    ax.set_ylabel("Число публикаций", labelpad=13)
    for bar, value in zip(bars, monthly["publications"]):
        ax.text(bar.get_x() + bar.get_width()/2, value + 3, number(value), ha="center", fontsize=11, weight="bold" if value == 132 else "normal")
    style_axis(ax)
    fig.text(.065, .406, "* Февраль 2025 и апрель 2026 охвачены частично: границы выгрузки — 13.02.2025 и 06.04.2026.", fontsize=10.5, color=MUTED)
    may_days = daily.loc[daily["date_moscow"].str.startswith("2025-05")].copy()
    day_numbers = pd.to_datetime(may_days["date_moscow"]).dt.day
    first_ten = int(may_days.loc[day_numbers.le(10), "publications"].sum())
    fig.text(.065, .35, f"Май по дням: {first_ten} публикаций за 1–10 мая", fontsize=13.5, weight="bold", color=NAVY)
    lower = fig.add_axes([.065, .16, .89, .155])
    lower.bar(day_numbers, may_days["publications"], width=.7, color=[ORANGE if d <= 10 else TEAL for d in day_numbers])
    lower.set_xlim(.2, 31.8)
    lower.set_xticks(range(1, 32), [str(day) for day in range(1, 32)], fontsize=9)
    lower.set_ylabel("Публикации", labelpad=13)
    lower.set_ylim(0, 22)
    lower.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
    style_axis(lower)
    footer(fig, "Нулевой столбец означает отсутствие записей за день в этом файле; полнота истории канала не подтверждена.")
    save(fig, "figures_01_activity.png")


def figure_views(monthly: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(16, 9.5))
    header(fig, "Медиана просмотров различается по месяцам", "Линия — медиана; светлая полоса — средние 50% публикаций (25–75-й процентили). Число публикаций указано под месяцем.")
    ax = fig.add_axes([.075, .27, .88, .53])
    x = np.arange(len(monthly))
    median = monthly["views_median"].to_numpy(dtype=float)
    q25 = monthly["views_q25"].to_numpy(dtype=float)
    q75 = monthly["views_q75"].to_numpy(dtype=float)
    ax.fill_between(x, q25, q75, color=LIGHT_TEAL, label="25–75-й процентили")
    ax.plot(x, median, color=TEAL, lw=2.7, marker="o", ms=7, label="Медиана")
    for idx, row in enumerate(monthly.itertuples()):
        if row.partial_boundary_month:
            ax.axvspan(idx-.34, idx+.34, color=GREY, alpha=.25, zorder=-1)
            ax.scatter([idx], [row.views_median], facecolor=PAPER, edgecolor=TEAL, s=90, linewidth=2, zorder=5)
    ax.set_xticks(x, month_labels(monthly, counts=True), fontsize=10)
    ax.set_xlim(-.4, len(monthly)-.6)
    ax.set_ylim(0, max(q75) * 1.25)
    ax.set_ylabel("Максимум просмотров внутри публикации", labelpad=14)
    style_axis(ax)
    for month, offset, label in (("2025-05", (10, -47), "Май: 702"), ("2025-11", (-28, 38), "Ноябрь: 3 171")):
        idx = int(monthly.index[monthly["month"].eq(month)][0])
        ax.annotate(label, (idx, median[idx]), xytext=offset, textcoords="offset points", fontsize=12, color=NAVY, weight="bold", arrowprops={"arrowstyle": "-", "color": MUTED}, bbox={"facecolor": PAPER, "edgecolor": "none", "pad": 3})
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=11)
    fig.text(.075, .16, "Накопленные счётчики; возраст публикаций различается. Это сравнение не доказывает рост или падение эффективности.", fontsize=11.2, color=TEXT)
    fig.text(.075, .123, "* Неполные пограничные месяцы. История численности подписчиков и единая дата замера отсутствуют.", fontsize=10.3, color=MUTED)
    footer(fig, "Источник просмотров: максимум по восстановленной группе. Просмотры не являются числом уникальных пользователей.")
    save(fig, "figures_02_views.png")


def concise_label(row, include_id: bool = True) -> str:
    anchor = int(row.anchor_message_id)
    title = SHORT_TITLES.get(anchor, shorten(str(row.text).replace("*", ""), width=48, placeholder="…"))
    return f"{title}\nID {anchor}" if include_id else title


def figure_leaders(posts: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(17, 13))
    header(fig, "У просмотров, реакций и пересылок разные лидеры", "Топ-5 публикаций по каждому показателю. Ось каждого блока имеет собственный масштаб; подписи указывают ID текстовой публикации.")
    specs = [
        ("views", "Просмотры", NAVY, .645),
        ("reactions_total", "Реакции", TEAL, .375),
        ("forwards", "Пересылки", ORANGE, .105),
    ]
    for metric, title, color, bottom in specs:
        top = posts.sort_values([metric, "anchor_message_id"], ascending=[False, True]).head(5)
        ax = fig.add_axes([.31, bottom, .635, .185])
        values = top[metric].to_numpy(dtype=float)
        positions = np.arange(5)
        ax.barh(positions, values, height=.60, color=color)
        ax.set_yticks(positions, [concise_label(row) for row in top.itertuples()], fontsize=11.2)
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.19)
        ax.set_title(title, loc="left", pad=15, color=color)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        for y, value in zip(positions, values):
            ax.text(value + max(values)*.014, y, number(value), va="center", ha="left", fontsize=12, weight="bold", color=color)
        style_axis(ax, horizontal=True)
    footer(fig, "Показатели публикации — максимум по группе; ссылка и ID максимального счётчика сохранены в publications.csv.", y=.036)
    save(fig, "figures_03_leaders.png")


def figure_comments(posts: pd.DataFrame) -> None:
    counts = [int(posts["comments"].eq(0).sum()), int(posts["comments"].gt(0).sum()), int(posts["comments"].isna().sum())]
    known = int(posts["comments"].count())
    no_comment_share = counts[0] / known * 100
    fig = plt.figure(figsize=(16, 9))
    header(fig, "Обсуждение в комментариях встречается редко", f"У {counts[0]} из {known} публикаций с известными данными нет комментариев — {percentage(no_comment_share)}. Ещё {counts[2]} значений неизвестны.")
    left = fig.add_axes([.045, .34, .31, .45])
    left.pie(counts, colors=[NAVY, TEAL, GREY], startangle=90, counterclock=False, wedgeprops={"width": .30, "edgecolor": PAPER, "linewidth": 3})
    left.text(0, .08, number(len(posts)), ha="center", va="center", fontsize=30, color=NAVY, weight="bold")
    left.text(0, -.18, "публикаций", ha="center", va="center", fontsize=12, color=MUTED)
    legend_texts = [f"Без комментариев: {counts[0]} ({percentage(counts[0]/len(posts)*100)})", f"Есть комментарии: {counts[1]} ({percentage(counts[1]/len(posts)*100)})", f"Нет данных: {counts[2]} ({percentage(counts[2]/len(posts)*100)})"]
    for idx, (color, text) in enumerate(zip([NAVY, TEAL, GREY], legend_texts)):
        fig.text(.075, .29-idx*.045, "●", color=color, fontsize=15, va="center")
        fig.text(.095, .29-idx*.045, text, fontsize=11.2, va="center")
    top = posts.loc[posts["comments"].notna()].sort_values(["comments", "anchor_message_id"], ascending=[False, True]).head(5)
    right = fig.add_axes([.665, .32, .285, .44])
    values = top["comments"].astype(int).to_numpy()
    y = np.arange(5)
    right.barh(y, values, color=TEAL, height=.57)
    labels = {
        1121: "Материалы конкурса\n«Великая Победа» · ID 1121",
        618: "Фото и видео участников\nID 618",
        1872: "50-летие высшей\nшколы милиции · ID 1872",
        2237: "Истории студенческой жизни\nID 2237",
        837: "Утренняя зарядка\nучастников сбора · ID 837",
    }
    right.set_yticks(y, [labels[int(r.anchor_message_id)] for r in top.itertuples()], fontsize=10.5)
    right.invert_yaxis()
    right.set_xlim(0, max(values)*1.19)
    right.set_title("Топ-5 по комментариям", loc="left", pad=20, fontsize=13)
    right.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    for yi, value in zip(y, values):
        right.text(value+.4, yi, str(value), va="center", color=TEAL, fontsize=12, weight="bold")
    style_axis(right, horizontal=True)
    fig.text(.075, .115, "Проценты на диаграмме рассчитаны от всех 411 публикаций; показатель 82,2% — только от 399 с известными комментариями.", fontsize=10.3, color=MUTED)
    footer(fig, "Комментарии — максимум по группе. Пропуски сохранены отдельно и не заменены нулями.")
    save(fig, "figures_04_comments.png")


def figure_quality(raw: pd.DataFrame, posts: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(16, 9.5))
    header(fig, "Компоненты альбомов меняют масштаб выгрузки", "Строка CSV не равна отдельной публикации. Суммирование всех строк многократно учитывает счётчики компонентов одного альбома.")
    specs = [
        ([len(raw), len(posts)], ["Строки CSV", "Восстановленные\nпубликации"], .56, "Единица анализа", f"В {number(len(raw)/len(posts), 2)} раза больше строк, чем публикаций"),
        ([int(raw.views.sum()), int(posts.views.sum())], ["Сумма по строкам", "Сумма максимумов\nпо публикациям"], .20, "Счётчики просмотров", f"В {number(raw.views.sum()/posts.views.sum(), 2)} раза различаются суммы"),
    ]
    for values, labels, bottom, title, note in specs:
        ax = fig.add_axes([.265, bottom, .68, .20])
        ax.barh([0, 1], values, color=[GREY, TEAL], height=.52)
        ax.set_yticks([0, 1], labels, fontsize=12)
        ax.invert_yaxis()
        ax.set_xlim(0, max(values)*1.18)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        for yi, value in enumerate(values):
            ax.text(value+max(values)*.012, yi, number(value), va="center", fontsize=14, weight="bold", color=NAVY if yi == 0 else TEAL)
        ax.set_title(f"{title}  ·  {note}", fontsize=13, color=NAVY, loc="left", pad=18)
        style_axis(ax, horizontal=True)
    fig.text(.075, .108, "Обе суммы просмотров — счётчики, а не уникальные пользователи. Один человек мог увидеть несколько публикаций.", fontsize=11.3, color=TEXT)
    footer(fig, "Группировка: соседние ID и неотрицательный интервал ≤ 1 с; два самостоятельных новогодних сообщения сохранены отдельно.")
    save(fig, "figures_05_data_quality.png")


def main() -> None:
    raw = read_source()
    posts = reconstruct(raw)
    monthly, daily = make_summaries(posts)
    quality = build_quality(raw, posts, monthly)
    if not quality["reconstruction"]["all_source_rows_accounted_for"]:
        raise ValueError("Не все исходные строки попали в восстановленные публикации.")
    if not quality["checks"]["reaction_sum_preserved"]:
        raise ValueError("Сумма реакций изменилась после группировки; требуется проверка.")
    for frame, filename in ((posts, "publications.csv"), (monthly, "monthly_summary.csv"), (daily, "daily_summary.csv")):
        frame.to_csv(ROOT / filename, index=False, encoding="utf-8-sig", float_format="%.8f")
    (ROOT / "quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    figure_activity(posts, monthly, daily)
    figure_views(monthly)
    figure_leaders(posts)
    figure_comments(posts)
    figure_quality(raw, posts)
    print(f"Готово: {len(raw)} строк → {len(posts)} восстановленных публикаций.")
    print(f"Медиана просмотров: {number(posts.views.median())}; реакций: {number(posts.reactions_total.median())}; пересылок: {number(posts.forwards.median())}.")
    print("Сохранены publications.csv, monthly_summary.csv, daily_summary.csv, quality.json и 5 PNG.")


if __name__ == "__main__":
    main()

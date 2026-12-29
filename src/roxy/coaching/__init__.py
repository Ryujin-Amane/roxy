"""Vocal coaching layer (rule-based + optional free-tier Gemini)."""

from .formatter import format_report_html, merge_insights
from .gemini import GeminiInsights, enrich_with_gemini
from .rules import CoachingFeedback, build_rule_coaching

__all__ = [
    "CoachingFeedback",
    "GeminiInsights",
    "build_rule_coaching",
    "enrich_with_gemini",
    "format_report_html",
    "merge_insights",
]

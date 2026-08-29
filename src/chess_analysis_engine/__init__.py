"""Clean chess analysis and descriptive statistics engine."""

from .corpus import CorpusIntakeReport, intake_corpus
from .coverage import CorpusCoverageIndex, build_coverage_index
from .models import GameAnalysis, MoveEvaluation, OpeningResolution
from .openings import opening_corpus_metadata
from .pipeline import AnalysisOptions, analyze_pgn_file
from .repair import CorpusRepairReport, repair_corpus
from .statistics import summarize_corpus
from .storage import AnalysisStore

__all__ = [
    "AnalysisOptions",
    "AnalysisStore",
    "CorpusIntakeReport",
    "CorpusRepairReport",
    "CorpusCoverageIndex",
    "GameAnalysis",
    "MoveEvaluation",
    "OpeningResolution",
    "analyze_pgn_file",
    "build_coverage_index",
    "intake_corpus",
    "opening_corpus_metadata",
    "repair_corpus",
    "summarize_corpus",
]
